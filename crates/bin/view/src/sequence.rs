//! Camera and sun keyframes, played back along Catmull-Rom splines.

use kajiya_simple::Vec3;

#[derive(Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct Sequence {
    items: Vec<SequenceItem>,
}

#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct MemOption<T> {
    item: T,
    pub is_some: bool,
}

impl<T> MemOption<T> {
    pub fn new(item: T) -> Self {
        Self {
            item,
            is_some: true,
        }
    }

    pub fn as_option(&self) -> Option<T>
    where
        T: Copy,
    {
        self.is_some.then_some(self.item)
    }

    pub fn unwrap_or(&self, other: T) -> T
    where
        T: Copy,
    {
        if self.is_some { self.item } else { other }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SequenceValue {
    pub camera_position: MemOption<Vec3>,
    pub camera_direction: MemOption<Vec3>,
    pub towards_sun: MemOption<Vec3>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SequenceFullValue {
    pub camera_position: Vec3,
    pub camera_direction: Vec3,
    pub towards_sun: Vec3,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SequenceItem {
    pub t: f32,
    pub value: SequenceValue,
}

impl SequenceItem {
    pub fn new(t: f32, value: SequenceValue) -> Self {
        Self { t, value }
    }
}

pub struct SequenceItemMut<'a> {
    pub value: &'a mut SequenceValue,
    pub duration: f32,
}

impl Sequence {
    pub fn add_keyframe(&mut self, after: Option<usize>, value: SequenceValue) {
        let idx = after.map_or_else(|| self.items.len(), |idx| idx + 1);

        let t_delta = 1.0;
        let prev_t = self
            .items
            .get(idx.saturating_sub(1))
            .map_or(-t_delta, |k| k.t);

        // Insert with the same `t` as the previous one, then shift after.
        self.items.insert(idx, SequenceItem::new(prev_t, value));
        self.apply_t_delta_from_index(idx, t_delta);
    }

    fn apply_t_delta_from_index(&mut self, start: usize, t_delta: f32) {
        for k in &mut self.items[start..] {
            k.t += t_delta;
        }
    }

    pub fn to_playback(&self) -> CameraPlaybackSequence {
        let spline = |get: fn(&SequenceValue) -> Option<Vec3>| {
            Spline::new(
                self.items
                    .iter()
                    .filter_map(|k| Some((k.t, get(&k.value)?)))
                    .collect(),
            )
        };
        CameraPlaybackSequence {
            duration: self.items.last().map_or(0.0, |item| item.t),
            camera_position_spline: spline(|v| v.camera_position.as_option()),
            camera_direction_spline: spline(|v| v.camera_direction.as_option()),
            towards_sun_spline: spline(|v| v.towards_sun.as_option()),
        }
    }

    pub fn get_item(&self, i: usize) -> Option<&SequenceItem> {
        self.items.get(i)
    }

    pub fn delete_key(&mut self, i: usize) {
        let t_delta = self
            .items
            .get(i + 1)
            .map_or(0.0, |next| self.items[i].t - next.t);

        self.items.remove(i);
        self.apply_t_delta_from_index(i, t_delta);
    }

    pub fn each_key(&mut self, mut callback: impl FnMut(usize, &mut SequenceItemMut)) {
        let len = self.items.len();
        for i in 0..len {
            let duration = self
                .items
                .get(i + 1)
                .map_or(1.0, |p_next| p_next.t - self.items[i].t);

            let item = self.items.get_mut(i).unwrap();
            let mut item = SequenceItemMut {
                value: &mut item.value,
                duration,
            };

            callback(i, &mut item);

            item.duration = item.duration.max(0.01);
            if item.duration != duration {
                let shift = item.duration - duration;
                self.apply_t_delta_from_index(i + 1, shift);
            }
        }
    }
}

/// A Catmull-Rom spline through `(t, value)` keys sorted by `t`, clamped to
/// the first and last keys outside their range.
struct Spline {
    keys: Vec<(f32, Vec3)>,
}

impl Spline {
    fn new(keys: Vec<(f32, Vec3)>) -> Self {
        Self { keys }
    }

    fn clamped_sample(&self, t: f32) -> Option<Vec3> {
        let keys = &self.keys;
        let (first, last) = (keys.first()?, keys.last()?);
        if t <= first.0 {
            return Some(first.1);
        }
        if t >= last.0 {
            return Some(last.1);
        }

        let i = keys.partition_point(|k| k.0 <= t) - 1;
        let (t1, p1) = keys[i];
        let (t2, p2) = keys[i + 1];
        let p0 = keys[i.saturating_sub(1)].1;
        let p3 = keys.get(i + 2).map_or(p2, |k| k.1);

        let u = if t2 > t1 { (t - t1) / (t2 - t1) } else { 0.0 };
        let u2 = u * u;
        let u3 = u2 * u;
        Some(
            0.5 * ((2.0 * p1)
                + (p2 - p0) * u
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                + (3.0 * p1 - p0 - 3.0 * p2 + p3) * u3),
        )
    }
}

pub struct CameraPlaybackSequence {
    duration: f32,
    camera_position_spline: Spline,
    camera_direction_spline: Spline,
    towards_sun_spline: Spline,
}

impl CameraPlaybackSequence {
    pub fn sample(&self, t: f32) -> Option<SequenceFullValue> {
        if t > self.duration {
            return None;
        }

        Some(SequenceFullValue {
            camera_position: self.camera_position_spline.clamped_sample(t)?,
            camera_direction: self.camera_direction_spline.clamped_sample(t)?,
            towards_sun: self.towards_sun_spline.clamped_sample(t)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spline_passes_through_its_keys() {
        let spline = Spline::new(vec![
            (0.0, Vec3::ZERO),
            (1.0, Vec3::X),
            (2.0, Vec3::new(1.0, 1.0, 0.0)),
        ]);
        assert_eq!(spline.clamped_sample(-1.0), Some(Vec3::ZERO));
        assert!(
            spline
                .clamped_sample(1.0)
                .unwrap()
                .abs_diff_eq(Vec3::X, 1e-6)
        );
        assert_eq!(spline.clamped_sample(5.0), Some(Vec3::new(1.0, 1.0, 0.0)));
    }
}
