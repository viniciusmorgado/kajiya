//! Single-sample weighted reservoirs for ReSTIR-style resampling.
//!
//! Ported from kajiya's `reservoir.hlsl` (Embark Studios, MIT OR Apache-2.0).

use crate::glam::{UVec2, Vec2};
use crate::hash::{hash1_mut, uint_to_u01_float};
use crate::pack::{pack_2x16f_uint, unpack_2x16f_uint};

/// Running state while merging a stream of reservoirs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reservoir1sppStreamState {
    /// Target pdf of the selected sample.
    pub p_q_sel: f32,
    /// Sum of the sample counts of the merged reservoirs.
    pub m_sum: f32,
}

impl Reservoir1sppStreamState {
    pub fn create() -> Self {
        Self {
            p_q_sel: 0.0,
            m_sum: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
#[cfg_attr(not(target_arch = "spirv"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Reservoir1spp {
    /// Sum of weights; not stored by [`Reservoir1spp::as_raw`].
    pub w_sum: f32,
    pub payload: u32,
    /// Number of samples seen (`M`).
    pub m: f32,
    /// Unbiased contribution weight (`W`).
    pub w: f32,
}

impl Reservoir1spp {
    pub fn create() -> Self {
        Self {
            w_sum: 0.0,
            payload: 0,
            m: 0.0,
            w: 0.0,
        }
    }

    /// Unpacks `(payload, half2(M, W))`; `w_sum` is reset to zero.
    pub fn from_raw(raw: UVec2) -> Self {
        let mw = unpack_2x16f_uint(raw.y);
        Self {
            w_sum: 0.0,
            payload: raw.x,
            m: mw.x,
            w: mw.y,
        }
    }

    pub fn as_raw(&self) -> UVec2 {
        UVec2::new(
            self.payload,
            pack_2x16f_uint(Vec2::new(self.m, self.w.max(0.0))),
        )
    }

    /// Streams in one candidate of weight `w`; returns whether it was
    /// selected. `rng` is advanced.
    pub fn update(&mut self, w: f32, sample_payload: u32, rng: &mut u32) -> bool {
        self.w_sum += w;
        self.m += 1.0;
        let dart = uint_to_u01_float(hash1_mut(rng));
        let prob = w / self.w_sum;

        if prob >= dart {
            self.payload = sample_payload;
            true
        } else {
            false
        }
    }

    /// Merges reservoir `r`, whose sample has target pdf `p_q` here.
    pub fn update_with_stream(
        &mut self,
        r: Reservoir1spp,
        p_q: f32,
        weight: f32,
        stream_state: &mut Reservoir1sppStreamState,
        sample_payload: u32,
        rng: &mut u32,
    ) -> bool {
        stream_state.m_sum += r.m;

        if self.update(p_q * weight * r.w * r.m, sample_payload, rng) {
            stream_state.p_q_sel = p_q;
            true
        } else {
            false
        }
    }

    /// Starts a stream with the first reservoir's sample.
    pub fn init_with_stream(
        &mut self,
        p_q: f32,
        weight: f32,
        stream_state: &mut Reservoir1sppStreamState,
        sample_payload: u32,
    ) {
        self.payload = sample_payload;
        self.w_sum = p_q * weight;
        self.m = if weight != 0.0 { 1.0 } else { 0.0 };
        self.w = weight;

        stream_state.p_q_sel = p_q;
        stream_state.m_sum = self.m;
    }

    /// Finalizes `M` and `W` after streaming.
    pub fn finish_stream(&mut self, state: Reservoir1sppStreamState) {
        self.m = state.m_sum;
        self.w = self.w_sum / (self.m * state.p_q_sel).max(1e-8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_invariants() {
        let mut r = Reservoir1spp::create();
        let mut rng = 1234;
        // The first non-zero candidate is always taken (prob = 1).
        assert!(r.update(0.5, 7, &mut rng));
        assert!(!r.update(0.0, 8, &mut rng));
        for i in 0..32 {
            r.update(0.25 + i as f32 * 0.1, 100 + i, &mut rng);
        }
        assert_eq!(r.m, 34.0);
        let expected_sum = 0.5 + (0..32).map(|i| 0.25 + i as f32 * 0.1).sum::<f32>();
        assert!((r.w_sum - expected_sum).abs() < 1e-3);
        assert!(r.payload == 7 || (100..132).contains(&r.payload));
    }

    #[test]
    fn selection_frequency_follows_weights() {
        let mut hits = 0;
        let mut rng = 99;
        for _ in 0..4000 {
            let mut r = Reservoir1spp::create();
            r.update(1.0, 1, &mut rng);
            r.update(3.0, 2, &mut rng);
            hits += (r.payload == 2) as u32;
        }
        let p = hits as f32 / 4000.0;
        assert!((p - 0.75).abs() < 0.03, "{p}");
    }

    #[test]
    fn stream_merge_and_raw_round_trip() {
        let mut state = Reservoir1sppStreamState::create();
        let mut r = Reservoir1spp::create();
        r.init_with_stream(2.0, 0.5, &mut state, 11);
        assert_eq!((r.m, state.m_sum, state.p_q_sel), (1.0, 1.0, 2.0));

        let other = Reservoir1spp {
            w_sum: 0.0,
            payload: 22,
            m: 4.0,
            w: 0.25,
        };
        let mut rng = 5;
        r.update_with_stream(other, 1.0, 1.0, &mut state, other.payload, &mut rng);
        r.finish_stream(state);
        assert_eq!(r.m, 5.0);
        assert!(r.w.is_finite() && r.w > 0.0);

        let back = Reservoir1spp::from_raw(r.as_raw());
        assert_eq!(back.payload, r.payload);
        assert_eq!(back.m, 5.0);
        assert!((back.w - r.w).abs() <= r.w * 1e-3);
    }
}
