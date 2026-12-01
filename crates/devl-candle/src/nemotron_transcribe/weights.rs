//! Header index and bounded per-tensor reads of the single-file checkpoint.
//!
//! The pinned `model.safetensors` is 67.5 GB. It is never memory mapped: the header is parsed
//! once, and each tensor is read with one positioned read into a host buffer of exactly its byte
//! length, copied to the target device, and released before the next read. Only tensors that a
//! component asks for are read, so the multi-token prediction heads, the word-timestamp head,
//! and the stored frontend copies used only by NeMo training are never touched.
//!
//! Tensor names are those of the NeMo export (`docs/ARCHITECTURE.md` Section 8.3), for example
//! `llm.model.layers.0.mixer.in_proj.weight` and `perception.encoder.asr_encoder.layers.0.attn.w_qkv.weight`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use candle_core::{DType, Device, Tensor};
use serde_json::Value;

use super::NemotronError;

/// File name of the pinned weights.
pub const PINNED_WEIGHTS_FILE: &str = "model.safetensors";
/// Byte size of the pinned weights at revision `c17667641642c4265ff2b7037dd101b7d4567634`.
pub const PINNED_WEIGHTS_SIZE: u64 = 67_496_013_734;
/// Largest accepted safetensors header.
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Location and layout of one stored tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// Stored element type.
    pub dtype: DType,
    /// Stored shape.
    pub shape: Vec<usize>,
    begin: u64,
    end: u64,
}

impl TensorInfo {
    /// Stored byte length.
    pub fn byte_len(&self) -> u64 {
        self.end - self.begin
    }
}

/// Parsed safetensors header of one file, with positioned reads of single tensors.
#[derive(Debug)]
pub struct CheckpointIndex {
    path: PathBuf,
    data_start: u64,
    tensors: HashMap<String, TensorInfo>,
    file: Mutex<File>,
}

fn parse_dtype(name: &str) -> Option<DType> {
    Some(match name {
        "BF16" => DType::BF16,
        "F16" => DType::F16,
        "F32" => DType::F32,
        "F64" => DType::F64,
        "U8" => DType::U8,
        "U32" => DType::U32,
        "I64" => DType::I64,
        _ => return None,
    })
}

impl CheckpointIndex {
    /// Parse the header of a safetensors file.
    ///
    /// Every entry is validated against the file size. Entries with a dtype Candle cannot hold
    /// are kept out of the index; reading them fails with [`NemotronError::InvalidCheckpoint`].
    pub fn open(path: &Path) -> Result<Self, NemotronError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes)?;
        let header_len = u64::from_le_bytes(len_bytes);
        if header_len == 0 || header_len > MAX_HEADER_BYTES || 8 + header_len > file_len {
            return Err(NemotronError::InvalidCheckpoint(format!(
                "bad safetensors header length {header_len} in {}",
                path.display()
            )));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header)?;
        let header: Value = serde_json::from_slice(&header).map_err(|e| {
            NemotronError::InvalidCheckpoint(format!("bad safetensors header JSON: {e}"))
        })?;
        let table = header.as_object().ok_or_else(|| {
            NemotronError::InvalidCheckpoint("safetensors header is not an object".into())
        })?;
        let data_start = 8 + header_len;
        let data_len = file_len - data_start;
        let mut tensors = HashMap::new();
        for (name, meta) in table {
            if name == "__metadata__" {
                continue;
            }
            let bad =
                |what: &str| NemotronError::InvalidCheckpoint(format!("tensor {name}: {what}"));
            let dtype_name = meta
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("no dtype"))?;
            let shape: Vec<usize> = meta
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| bad("no shape"))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| bad("bad shape"))
                })
                .collect::<Result<_, _>>()?;
            let offsets = meta
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| bad("no data_offsets"))?;
            let begin = offsets[0].as_u64().ok_or_else(|| bad("bad offset"))?;
            let end = offsets[1].as_u64().ok_or_else(|| bad("bad offset"))?;
            if begin > end || end > data_len {
                return Err(bad("data_offsets outside the file"));
            }
            let Some(dtype) = parse_dtype(dtype_name) else {
                continue;
            };
            let bytes = shape
                .iter()
                .try_fold(dtype.size_in_bytes() as u64, |b, &d| {
                    b.checked_mul(d as u64)
                })
                .ok_or_else(|| bad("tensor byte length overflows"))?;
            if end - begin != bytes {
                return Err(bad("data_offsets inconsistent with shape"));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    begin,
                    end,
                },
            );
        }
        Ok(Self {
            path: path.to_path_buf(),
            data_start,
            tensors,
            file: Mutex::new(file),
        })
    }

    /// Open `model.safetensors` in `checkpoint_dir` after checking its pinned byte size.
    ///
    /// The size check guards against a different revision or a truncated file. It is not a
    /// content hash; the sha256 in `docs/ARCHITECTURE.md` Section 8.2 is verified outside the
    /// process.
    pub fn open_pinned(checkpoint_dir: &Path) -> Result<Self, NemotronError> {
        let path = checkpoint_dir.join(PINNED_WEIGHTS_FILE);
        let size = std::fs::metadata(&path)
            .map_err(|e| NemotronError::InvalidCheckpoint(format!("{}: {e}", path.display())))?
            .len();
        if size != PINNED_WEIGHTS_SIZE {
            return Err(NemotronError::InvalidCheckpoint(format!(
                "{} is {size} bytes, expected {PINNED_WEIGHTS_SIZE} for the pinned revision",
                path.display()
            )));
        }
        Self::open(&path)
    }

    /// Path of the indexed file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Layout of `name`, if present with a supported dtype.
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Names of all indexed tensors.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Read `name` in its stored dtype onto `device`, checking the expected shape.
    pub fn read(
        &self,
        name: &str,
        shape: &[usize],
        device: &Device,
    ) -> Result<Tensor, NemotronError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| NemotronError::InvalidCheckpoint(format!("missing tensor {name}")))?;
        if info.shape != shape {
            return Err(NemotronError::InvalidCheckpoint(format!(
                "tensor {name} has shape {:?}, expected {shape:?}",
                info.shape
            )));
        }
        let len = usize::try_from(info.byte_len()).map_err(|_| {
            NemotronError::InvalidCheckpoint(format!("tensor {name} does not fit in memory"))
        })?;
        let mut buf = vec![0u8; len];
        {
            let mut file = self.file.lock().map_err(|_| {
                NemotronError::InvalidCheckpoint("checkpoint reader poisoned".into())
            })?;
            file.seek(SeekFrom::Start(self.data_start + info.begin))?;
            file.read_exact(&mut buf)?;
        }
        Ok(Tensor::from_raw_buffer(&buf, info.dtype, shape, device)?)
    }

    /// Read `name` and convert it to `dtype` on `device`.
    pub fn read_as(
        &self,
        name: &str,
        shape: &[usize],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor, NemotronError> {
        Ok(self.read(name, shape, device)?.to_dtype(dtype)?)
    }
}

/// Source of weights by checkpoint name: the real index or an in-memory map for tests.
pub trait WeightSource {
    /// Tensor `name` with the given stored shape, converted to `dtype` on `device`.
    fn tensor(
        &self,
        name: &str,
        shape: &[usize],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor, NemotronError>;
}

impl WeightSource for CheckpointIndex {
    fn tensor(
        &self,
        name: &str,
        shape: &[usize],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor, NemotronError> {
        self.read_as(name, shape, dtype, device)
    }
}

impl WeightSource for std::collections::HashMap<String, Tensor> {
    fn tensor(
        &self,
        name: &str,
        shape: &[usize],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor, NemotronError> {
        let t = self
            .get(name)
            .ok_or_else(|| NemotronError::InvalidCheckpoint(format!("missing tensor {name}")))?;
        if t.dims() != shape {
            return Err(NemotronError::InvalidCheckpoint(format!(
                "tensor {name} has shape {:?}, expected {shape:?}",
                t.dims()
            )));
        }
        Ok(t.to_device(device)?.to_dtype(dtype)?)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Write a safetensors file from `(name, dtype, shape, bytes)` entries.
    pub(crate) fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let begin = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()]}),
            );
        }
        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(data);
        std::fs::write(path, file).unwrap();
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("devl-nemotron-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_selected_tensor_with_shape_and_dtype() {
        let dir = temp_dir("weights");
        let path = dir.join("m.safetensors");
        let f32s: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        // 1.5 as BF16 is 0x3FC0.
        write_safetensors(
            &path,
            &[
                ("a", "F32", vec![2, 2], f32s),
                ("b", "BF16", vec![1], 0x3FC0_u16.to_le_bytes().to_vec()),
                ("empty", "BF16", vec![0], vec![]),
                ("bool", "BOOL", vec![1], vec![1]),
            ],
        );
        let index = CheckpointIndex::open(&path).unwrap();
        let a = index.read("a", &[2, 2], &Device::Cpu).unwrap();
        assert_eq!(
            a.to_vec2::<f32>().unwrap(),
            vec![vec![1.0, 2.0], vec![3.0, 4.0]]
        );
        let b = index.read_as("b", &[1], DType::F32, &Device::Cpu).unwrap();
        assert_eq!(b.to_vec1::<f32>().unwrap(), vec![1.5]);
        assert_eq!(index.info("empty").unwrap().byte_len(), 0);
        assert!(index.info("bool").is_none());
        assert!(matches!(
            index.read("a", &[4], &Device::Cpu),
            Err(NemotronError::InvalidCheckpoint(_))
        ));
        assert!(matches!(
            index.read("missing", &[1], &Device::Cpu),
            Err(NemotronError::InvalidCheckpoint(_))
        ));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_inconsistent_headers_and_unpinned_files() {
        let dir = temp_dir("weights-bad");
        let path = dir.join("bad.safetensors");
        write_safetensors(
            &path,
            &[("w", "F32", vec![4], 1.0f32.to_le_bytes().to_vec())],
        );
        assert!(matches!(
            CheckpointIndex::open(&path),
            Err(NemotronError::InvalidCheckpoint(_))
        ));
        let header =
            br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[18446744073709551611,18446744073709551615]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        std::fs::write(&path, file).unwrap();
        assert!(CheckpointIndex::open(&path).is_err());
        std::fs::write(&path, [0u8; 4]).unwrap();
        assert!(CheckpointIndex::open(&path).is_err());
        // Any file named model.safetensors with the wrong size is rejected before parsing.
        write_safetensors(
            &dir.join(PINNED_WEIGHTS_FILE),
            &[("w", "F32", vec![1], 1.0f32.to_le_bytes().to_vec())],
        );
        assert!(matches!(
            CheckpointIndex::open_pinned(&dir),
            Err(NemotronError::InvalidCheckpoint(_))
        ));
        std::fs::remove_dir_all(&dir).ok();
    }
}
