use anyhow::{Result, bail};

/// Cosine similarity between two vectors.
///
/// - Returns 0.0 if either vector has zero norm (this includes empty vectors).
/// - Returns an error if the vectors have different lengths.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        bail!("vectors have different lengths: {} vs {}", a.len(), b.len());
    }

    let norm_a = dot(a, a).sqrt();
    let norm_b = dot(b, b).sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        return Ok(0.0);
    }

    Ok(dot(a, b) / (norm_a * norm_b))
}

/// Dot product of two slices of equal length.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(x: f32, y: f32) -> bool {
        (x - y).abs() < 1e-6
    }

    #[test]
    fn identical_vectors_are_1() {
        assert!(approx_eq(
            cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]).unwrap(),
            1.0
        ));
        assert!(approx_eq(
            cosine_similarity(&[1.0, 1.0], &[1.0, 1.0]).unwrap(),
            1.0
        ));
    }

    #[test]
    fn orthogonal_vectors_are_0() {
        assert!(approx_eq(
            cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).unwrap(),
            0.0
        ));
    }

    #[test]
    fn opposite_vectors_are_minus_1() {
        assert!(approx_eq(
            cosine_similarity(&[1.0, 2.0], &[-1.0, -2.0]).unwrap(),
            -1.0
        ));
    }

    #[test]
    fn length_does_not_matter_only_direction() {
        assert!(approx_eq(
            cosine_similarity(&[1.0, 2.0], &[10.0, 20.0]).unwrap(),
            1.0
        ));
    }

    #[test]
    fn hand_computed_example() {
        // 32 / (sqrt(14) * sqrt(77)) ≈ 0.974_631_8
        let got = cosine_similarity(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap();
        assert!(approx_eq(got, 0.974_631_8), "got {got}");
    }

    #[test]
    fn zero_vector_gives_0() {
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 2.0]).unwrap(), 0.0);
        assert_eq!(cosine_similarity(&[1.0, 2.0], &[0.0, 0.0]).unwrap(), 0.0);
    }

    #[test]
    fn empty_vectors_give_0() {
        assert_eq!(cosine_similarity(&[], &[]).unwrap(), 0.0);
    }

    #[test]
    fn different_lengths_return_error() {
        assert!(cosine_similarity(&[1.0, 2.0], &[1.0, 2.0, 3.0]).is_err());
    }
}
