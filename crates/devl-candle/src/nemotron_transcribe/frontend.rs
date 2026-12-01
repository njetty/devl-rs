//! Log-mel frontend of the Nemotron 3.5 Transcribe processor for one clip.
//!
//! Reproduces `NemotronAsrStreamingFeatureExtractor` (Transformers 5.24.1) as the processor calls
//! it for a single unpadded clip (`docs/ARCHITECTURE.md` Section 8.4):
//!
//! 1. pre-emphasis `y[0] = x[0]`, `y[i] = x[i] - 0.97 x[i - 1]` in F32;
//! 2. centered STFT, `n_fft` 512, hop 160, the 400-sample symmetric Hann window rounded to BF16
//!    and centered in 512 samples, zero padding of 256 samples at both ends;
//! 3. power spectrum as `sqrt(re^2 + im^2)^2` in F32, the Slaney mel filter bank rounded to BF16,
//!    and `ln(x + 2^-24)`;
//! 4. `F = floor(samples / 160)` valid frames; the extra frame of the centered STFT is zeroed and
//!    the frames are zero-padded to a multiple of 8.
//!
//! The filter bank and window are taken from the checkpoint tensors
//! `perception.preprocessor.featurizer.{fb,window}`, which equal the upstream BF16-rounded values
//! bit for bit (checked against the pinned revision while writing this module). The FFT runs in
//! F64 on F32 inputs and rounds back to F32, so values can differ from the upstream F32 FFT in the
//! last bits. No dither is applied.

use candle_core::{DType, Device, Tensor};

use super::NemotronError;
use super::config::{
    HOP_LENGTH, MAX_ENCODER_FRAMES, SUBSAMPLING_FACTOR, encoder_frame_count, feature_frame_count,
    padded_feature_frames,
};
use super::weights::CheckpointIndex;
use crate::qwen3_asr::frontend::MixedRadixFft;

/// Required input sample rate in Hz.
pub const SAMPLE_RATE_HZ: usize = 16_000;
/// FFT size in samples.
pub const N_FFT: usize = 512;
/// Window length in samples.
pub const WIN_LENGTH: usize = 400;
/// Frequency bins of one frame (`N_FFT / 2 + 1`).
pub const NUM_FREQUENCY_BINS: usize = N_FFT / 2 + 1;
/// Pre-emphasis coefficient.
pub const PREEMPHASIS: f32 = 0.97;
/// Additive guard inside the logarithm (`2^-24`).
pub const LOG_GUARD: f32 = 5.960_464_5e-8;
/// Shortest clip: one valid feature frame.
pub const MIN_SAMPLES: usize = HOP_LENGTH;
/// Longest clip whose padded encoder frames fit one 500-frame chunk (just under 40 s).
///
/// `640_000` samples (exactly 40 s) give 4000 valid frames plus the masked STFT frame, which pad
/// to 501 encoder frames and would need a second chunk.
pub const MAX_SAMPLES: usize = MAX_ENCODER_FRAMES * SUBSAMPLING_FACTOR * HOP_LENGTH - 1;

/// Checkpoint name of the BF16 mel filter bank (`[1, 128, 257]`).
pub const FILTER_BANK_TENSOR: &str = "perception.preprocessor.featurizer.fb";
/// Checkpoint name of the BF16 analysis window (`[400]`).
pub const WINDOW_TENSOR: &str = "perception.preprocessor.featurizer.window";

/// Log-mel features of one clip, frame-major (`[frames, num_mel_bins]`).
#[derive(Debug, Clone, PartialEq)]
pub struct NemotronFeatures {
    num_mel_bins: usize,
    valid_frames: usize,
    data: Vec<f32>,
}

impl NemotronFeatures {
    /// Wrap frame-major values (for example upstream reference features) after validating the
    /// padding layout: `frames` a positive multiple of 8, `valid` in `1..frames`.
    pub fn from_parts(
        num_mel_bins: usize,
        valid_frames: usize,
        data: Vec<f32>,
    ) -> Result<Self, NemotronError> {
        let frames = data.len().checked_div(num_mel_bins).unwrap_or(0);
        if num_mel_bins == 0
            || frames * num_mel_bins != data.len()
            || frames == 0
            || !frames.is_multiple_of(SUBSAMPLING_FACTOR)
            || valid_frames == 0
            || valid_frames > frames
            || frames > MAX_ENCODER_FRAMES * SUBSAMPLING_FACTOR
        {
            return Err(NemotronError::InvalidInput(format!(
                "{} values with {num_mel_bins} bins and {valid_frames} valid frames",
                data.len()
            )));
        }
        Ok(Self {
            num_mel_bins,
            valid_frames,
            data,
        })
    }

    /// Mel bins per frame.
    pub fn num_mel_bins(&self) -> usize {
        self.num_mel_bins
    }

    /// Valid frames `F`.
    pub fn valid_frames(&self) -> usize {
        self.valid_frames
    }

    /// Frames after padding, a multiple of 8.
    pub fn frames(&self) -> usize {
        self.data.len() / self.num_mel_bins
    }

    /// Encoder frames the padded features produce (`frames / 8`).
    pub fn encoder_frames(&self) -> usize {
        self.frames() / SUBSAMPLING_FACTOR
    }

    /// Audio tokens of the prompt (`ceil(F / 8)`).
    pub fn audio_tokens(&self) -> usize {
        self.valid_frames.div_ceil(SUBSAMPLING_FACTOR)
    }

    /// Frame-major values, zero on padding frames.
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Features as an F32 `[frames, num_mel_bins]` tensor.
    pub fn to_tensor(&self, device: &Device) -> Result<Tensor, NemotronError> {
        Ok(Tensor::from_slice(
            &self.data,
            (self.frames(), self.num_mel_bins),
            device,
        )?)
    }
}

/// Validate a clip against the single-chunk sample range and the PCM value range.
pub fn validate_pcm(pcm: &[f32]) -> Result<(), NemotronError> {
    if pcm.len() < MIN_SAMPLES {
        return Err(NemotronError::AudioTooShort {
            samples: pcm.len(),
            min_samples: MIN_SAMPLES,
        });
    }
    if pcm.len() > MAX_SAMPLES {
        return Err(NemotronError::AudioTooLong {
            samples: pcm.len(),
            max_samples: MAX_SAMPLES,
        });
    }
    if let Some((index, &value)) = pcm
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite() || v.abs() > 1.0)
    {
        return Err(NemotronError::InvalidSample { index, value });
    }
    debug_assert!(encoder_frame_count(pcm.len()) <= MAX_ENCODER_FRAMES);
    Ok(())
}

/// Reusable frontend holding the filter bank, the centered window, and the FFT twiddles.
#[derive(Debug, Clone)]
pub struct NemotronFrontend {
    num_mel_bins: usize,
    filters: Vec<f32>,
    window: Vec<f32>,
    fft: MixedRadixFft,
}

impl NemotronFrontend {
    /// Build from a `[num_mel_bins, 257]` filter bank and a 400-sample window.
    pub fn new(
        num_mel_bins: usize,
        filters: Vec<f32>,
        window: &[f32],
    ) -> Result<Self, NemotronError> {
        if num_mel_bins == 0 || filters.len() != num_mel_bins * NUM_FREQUENCY_BINS {
            return Err(NemotronError::InvalidConfig(format!(
                "filter bank has {} values, expected {num_mel_bins} x {NUM_FREQUENCY_BINS}",
                filters.len()
            )));
        }
        if window.len() != WIN_LENGTH {
            return Err(NemotronError::InvalidConfig(format!(
                "window has {} samples, expected {WIN_LENGTH}",
                window.len()
            )));
        }
        if filters.iter().chain(window).any(|v| !v.is_finite()) {
            return Err(NemotronError::InvalidConfig(
                "filter bank or window is not finite".into(),
            ));
        }
        // `torch.stft` centers a shorter window in `n_fft` samples.
        let left = (N_FFT - WIN_LENGTH) / 2;
        let mut centered = vec![0.0f32; N_FFT];
        centered[left..left + WIN_LENGTH].copy_from_slice(window);
        Ok(Self {
            num_mel_bins,
            filters,
            window: centered,
            fft: MixedRadixFft::new(N_FFT),
        })
    }

    /// Build from the checkpoint copies of the BF16 filter bank and window.
    pub fn from_checkpoint(index: &CheckpointIndex) -> Result<Self, NemotronError> {
        let bins = index
            .info(FILTER_BANK_TENSOR)
            .and_then(|i| i.shape.get(1).copied())
            .ok_or_else(|| {
                NemotronError::InvalidCheckpoint(format!("missing {FILTER_BANK_TENSOR}"))
            })?;
        let filters = index
            .read_as(
                FILTER_BANK_TENSOR,
                &[1, bins, NUM_FREQUENCY_BINS],
                DType::F32,
                &Device::Cpu,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let window = index
            .read_as(WINDOW_TENSOR, &[WIN_LENGTH], DType::F32, &Device::Cpu)?
            .to_vec1::<f32>()?;
        Self::new(bins, filters, &window)
    }

    /// Mel bins per frame.
    pub fn num_mel_bins(&self) -> usize {
        self.num_mel_bins
    }

    /// Compute padded log-mel features for one validated clip.
    pub fn compute(&self, pcm: &[f32]) -> Result<NemotronFeatures, NemotronError> {
        validate_pcm(pcm)?;
        let samples = pcm.len();
        let valid = feature_frame_count(samples);
        let frames = padded_feature_frames(samples);
        let bins = self.num_mel_bins;
        let pad = N_FFT / 2;

        let mut padded = vec![0.0f32; samples + 2 * pad];
        padded[pad] = pcm[0];
        for i in 1..samples {
            padded[pad + i] = pcm[i] - PREEMPHASIS * pcm[i - 1];
        }

        let mut data = vec![0.0f32; frames * bins];
        let mut buf = vec![(0.0f64, 0.0f64); N_FFT];
        let mut power = vec![0.0f32; NUM_FREQUENCY_BINS];
        for frame in 0..valid {
            let seg = &padded[frame * HOP_LENGTH..frame * HOP_LENGTH + N_FFT];
            for ((slot, &s), &w) in buf.iter_mut().zip(seg).zip(&self.window) {
                *slot = ((s * w) as f64, 0.0);
            }
            let spectrum = self.fft.transform(&buf);
            for (p, &(re, im)) in power.iter_mut().zip(&spectrum) {
                let (re, im) = (re as f32, im as f32);
                let magnitude = (re * re + im * im).sqrt();
                *p = magnitude * magnitude;
            }
            let row = &mut data[frame * bins..(frame + 1) * bins];
            for (bin, out) in row.iter_mut().enumerate() {
                let filter =
                    &self.filters[bin * NUM_FREQUENCY_BINS..(bin + 1) * NUM_FREQUENCY_BINS];
                let mel: f64 = filter
                    .iter()
                    .zip(&power)
                    .map(|(&w, &p)| w as f64 * p as f64)
                    .sum();
                *out = (mel as f32 + LOG_GUARD).ln();
            }
        }
        Ok(NemotronFeatures {
            num_mel_bins: bins,
            valid_frames: valid,
            data,
        })
    }
}

/// Upstream window: `torch.hann_window(400, periodic=False)` in F32, rounded to BF16.
///
/// Provided for checkpoint-free use. The checkpoint copy is preferred by
/// [`NemotronFrontend::from_checkpoint`].
pub fn symmetric_hann_bf16() -> Result<Vec<f32>, NemotronError> {
    let n = WIN_LENGTH;
    let raw: Vec<f32> = (0..n)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64;
            (0.5 - 0.5 * phase.cos()) as f32
        })
        .collect();
    Ok(Tensor::from_vec(raw, n, &Device::Cpu)?
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frontend() -> NemotronFrontend {
        // Synthetic triangular filters; the real bank comes from the checkpoint.
        let bins = 4;
        let mut filters = vec![0.0f32; bins * NUM_FREQUENCY_BINS];
        for b in 0..bins {
            for k in 0..NUM_FREQUENCY_BINS {
                if k / 64 == b {
                    filters[b * NUM_FREQUENCY_BINS + k] = 1.0 / 64.0;
                }
            }
        }
        NemotronFrontend::new(bins, filters, &symmetric_hann_bf16().unwrap()).unwrap()
    }

    fn sine(len: usize, hz: f32) -> Vec<f32> {
        (0..len)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * hz * i as f32 / 16_000.0).sin())
            .collect()
    }

    #[test]
    fn sample_bounds_are_single_chunk() {
        assert_eq!(MAX_SAMPLES, 639_999);
        assert_eq!(padded_feature_frames(MAX_SAMPLES) / SUBSAMPLING_FACTOR, 500);
        assert_eq!(
            padded_feature_frames(MAX_SAMPLES + 1) / SUBSAMPLING_FACTOR,
            501
        );
        let fe = frontend();
        assert!(matches!(
            fe.compute(&[]),
            Err(NemotronError::AudioTooShort { samples: 0, .. })
        ));
        assert!(matches!(
            fe.compute(&[0.0; MIN_SAMPLES - 1]),
            Err(NemotronError::AudioTooShort { .. })
        ));
        assert!(matches!(
            fe.compute(&vec![0.0; MAX_SAMPLES + 1]),
            Err(NemotronError::AudioTooLong { .. })
        ));
        let f = fe.compute(&vec![0.0; MAX_SAMPLES]).unwrap();
        assert_eq!(
            (f.valid_frames(), f.frames(), f.encoder_frames()),
            (3999, 4000, 500)
        );
        let f = fe.compute(&[0.0; MIN_SAMPLES]).unwrap();
        assert_eq!((f.valid_frames(), f.frames(), f.audio_tokens()), (1, 8, 1));
    }

    #[test]
    fn invalid_samples_are_rejected() {
        let fe = frontend();
        let mut pcm = sine(1600, 440.0);
        pcm[7] = f32::NAN;
        assert!(matches!(
            fe.compute(&pcm),
            Err(NemotronError::InvalidSample { index: 7, .. })
        ));
        pcm[7] = 1.5;
        assert!(matches!(
            fe.compute(&pcm),
            Err(NemotronError::InvalidSample { index: 7, .. })
        ));
        pcm[7] = -1.0;
        assert!(fe.compute(&pcm).is_ok());
    }

    #[test]
    fn padding_frames_are_zero_and_masked_frame_counts_follow_processor() {
        let fe = frontend();
        // F = 8 is a multiple of 8: the masked STFT frame adds a whole padded encoder frame.
        let f = fe.compute(&sine(1280, 300.0)).unwrap();
        assert_eq!(
            (f.valid_frames(), f.frames(), f.encoder_frames()),
            (8, 16, 2)
        );
        assert_eq!(f.audio_tokens(), 1);
        let bins = f.num_mel_bins();
        assert!(f.as_slice()[8 * bins..].iter().all(|&v| v == 0.0));
        assert!(f.as_slice()[..8 * bins].iter().all(|&v| v != 0.0));
        let t = f.to_tensor(&Device::Cpu).unwrap();
        assert_eq!(t.dims(), &[16, bins]);
    }

    #[test]
    fn deterministic_and_silence_hits_log_guard() {
        let fe = frontend();
        let pcm = sine(4000, 1000.0);
        assert_eq!(fe.compute(&pcm).unwrap(), fe.compute(&pcm).unwrap());
        let silent = fe.compute(&[0.0; 800]).unwrap();
        let guard = LOG_GUARD.ln();
        assert!(silent.as_slice()[..5 * 4].iter().all(|&v| v == guard));
    }

    #[test]
    fn earlier_frames_depend_only_on_their_samples() {
        // Appending audio changes only frames whose 512-sample span reaches the new samples
        // (Section 8.4 crop test). Frame t spans padded [160 t, 160 t + 512), i.e. original
        // samples [160 t - 256, 160 t + 256).
        let fe = frontend();
        let long = sine(3200, 700.0);
        let a = fe.compute(&long[..1600]).unwrap();
        let b = fe.compute(&long).unwrap();
        let bins = a.num_mel_bins();
        for t in 0..a.valid_frames() {
            let same =
                a.as_slice()[t * bins..(t + 1) * bins] == b.as_slice()[t * bins..(t + 1) * bins];
            assert_eq!(same, 160 * t + 256 <= 1600, "frame {t}");
        }
    }

    #[test]
    fn constructor_validates_shapes() {
        assert!(NemotronFrontend::new(2, vec![0.0; 10], &[0.0; WIN_LENGTH]).is_err());
        assert!(NemotronFrontend::new(1, vec![0.0; NUM_FREQUENCY_BINS], &[0.0; 3]).is_err());
        let w = symmetric_hann_bf16().unwrap();
        assert_eq!(w[0], 0.0);
        assert_eq!(w[199], w[200]);
    }
}
