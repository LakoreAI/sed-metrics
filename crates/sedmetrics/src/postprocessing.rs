//! From frame scores to events.
//!
//! Specification: `docs/postprocessing.md`.

/// Maximal runs of frames with `score >= threshold`, as `[start, end)` frame
/// indices.
pub fn active_runs(scores: &[f64], threshold: f64) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = None;
    for (frame, score) in scores.iter().enumerate() {
        match (*score >= threshold, start) {
            (true, None) => start = Some(frame),
            (false, Some(first)) => {
                runs.push((first, frame));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(first) = start {
        runs.push((first, scores.len()));
    }
    runs
}

/// Median over `width` frames centred on each frame.
///
/// Frames before the first and after the last take the value of the nearest
/// frame. `width` must be odd and the scores finite.
pub fn median_filter(scores: &[f64], width: usize) -> Result<Vec<f64>, &'static str> {
    if width % 2 == 0 {
        return Err("the median filter width must be a positive odd number of frames");
    }
    if scores.iter().any(|score| !score.is_finite()) {
        return Err("scores must be finite");
    }
    if scores.is_empty() || width == 1 {
        return Ok(scores.to_vec());
    }
    let half = width / 2;
    let last = scores.len() - 1;
    let at = |position: usize| scores[position.saturating_sub(half).min(last)];
    // `at(p)` is the padded signal; frame `i` sees positions `i..i + width`.
    let mut window: Vec<f64> = (0..width).map(at).collect();
    window.sort_by(f64::total_cmp);
    let mut filtered = Vec::with_capacity(scores.len());
    filtered.push(window[half]);
    for frame in 1..scores.len() {
        let leaving = at(frame - 1);
        let entering = at(frame - 1 + width);
        window.remove(window.partition_point(|value| value.total_cmp(&leaving).is_lt()));
        window.insert(
            window.partition_point(|value| value.total_cmp(&entering).is_lt()),
            entering,
        );
        filtered.push(window[half]);
    }
    Ok(filtered)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_matches_sorting_every_window() {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let frames = 1 + (next() % 25) as usize;
            // Few levels, so that windows hold ties.
            let scores: Vec<f64> = (0..frames).map(|_| (next() % 6) as f64 / 5.0).collect();
            for width in [1, 3, 5, 9, 41] {
                let half = (width / 2) as i64;
                let expected: Vec<f64> = (0..frames as i64)
                    .map(|centre| {
                        let mut window: Vec<f64> = (centre - half..=centre + half)
                            .map(|i| scores[i.clamp(0, frames as i64 - 1) as usize])
                            .collect();
                        window.sort_by(f64::total_cmp);
                        window[half as usize]
                    })
                    .collect();
                assert_eq!(median_filter(&scores, width).unwrap(), expected);
            }
        }
    }

    #[test]
    fn rejects_even_widths_and_non_finite_scores() {
        assert!(median_filter(&[0.0], 0).is_err());
        assert!(median_filter(&[0.0], 4).is_err());
        assert!(median_filter(&[f64::NAN], 3).is_err());
        assert_eq!(median_filter(&[], 3).unwrap(), Vec::<f64>::new());
    }

    #[test]
    fn runs_include_scores_equal_to_the_threshold() {
        assert_eq!(
            active_runs(&[0.5, 0.4, 0.5, 0.6], 0.5),
            vec![(0, 1), (2, 4)]
        );
        assert!(active_runs(&[0.1], 0.5).is_empty());
    }
}
