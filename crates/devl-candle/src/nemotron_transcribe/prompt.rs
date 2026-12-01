//! Default transcription prompt of the pinned processor (`docs/ARCHITECTURE.md` Sections 8.6, 8.11).
//!
//! `apply_transcription_request` with the default instruction and thinking disabled tokenizes to
//! 43 prefix ids, one placeholder per audio token, and 8 suffix ids. The ids below are the
//! observed output of the pinned processor; the opt-in reference test compares them with the
//! recorded prompt.

/// Placeholder id replaced by the audio embeddings (outside the 131072-entry vocabulary).
pub const AUDIO_TOKEN_ID: u32 = 131_072;
/// Single stop id (`<|im_end|>`).
pub const EOS_TOKEN_ID: u32 = 11;

/// `<|im_start|>system\n<|im_end|>\n<|im_start|>user\n` and the default instruction plus a space.
pub const PROMPT_PREFIX_IDS: [u32; 43] = [
    10, 25708, 1010, 11, 1010, 10, 3263, 1010, 32535, 15661, 1046, 26242, 1058, 1435, 29930, 1046,
    1488, 3592, 1058, 10564, 94503, 1044, 3907, 12369, 1428, 1321, 124440, 1046, 6392, 33361, 1058,
    34315, 65656, 1321, 8961, 3229, 1046, 27039, 1058, 21482, 2342, 1046, 1032,
];

/// `<|im_end|>\n<|im_start|>assistant\n<think></think>`.
pub const PROMPT_SUFFIX_IDS: [u32; 8] = [11, 1010, 10, 1503, 19464, 1010, 12, 13];

/// Full prompt ids for `audio_tokens` placeholders (`51 + audio_tokens` ids).
pub fn prompt_ids(audio_tokens: usize) -> Vec<u32> {
    let mut ids =
        Vec::with_capacity(PROMPT_PREFIX_IDS.len() + audio_tokens + PROMPT_SUFFIX_IDS.len());
    ids.extend_from_slice(&PROMPT_PREFIX_IDS);
    ids.extend(std::iter::repeat_n(AUDIO_TOKEN_ID, audio_tokens));
    ids.extend_from_slice(&PROMPT_SUFFIX_IDS);
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_length_is_51_plus_audio_tokens() {
        let ids = prompt_ids(172);
        assert_eq!(ids.len(), 223);
        assert_eq!(ids.iter().filter(|&&i| i == AUDIO_TOKEN_ID).count(), 172);
        assert_eq!(ids[43], AUDIO_TOKEN_ID);
        assert_eq!(ids[214], AUDIO_TOKEN_ID);
        assert_eq!(ids[215], EOS_TOKEN_ID);
    }
}
