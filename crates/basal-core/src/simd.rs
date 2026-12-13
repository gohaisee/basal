//! Isolated SIMD-accelerated vector kernels with exact scalar fallbacks.
//!
//! All other modules in `basal-core` remain `#![deny(unsafe_code)]`.

#[allow(unsafe_code)]
mod inner {
    /// Computes the dot product of two equal-length `f32` slices.
    #[inline]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        #[cfg(target_arch = "aarch64")]
        {
            if n >= 16 {
                // SAFETY: NEON is always available on aarch64 and bounds are checked via `chunks`.
                return unsafe { dot_neon(&a[..n], &b[..n]) };
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if n >= 16 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 detection passed and bounds are checked.
                return unsafe { dot_avx2(&a[..n], &b[..n]) };
            }
        }
        dot_scalar(&a[..n], &b[..n])
    }

    /// Computes `dst[i] += alpha * src[i]` in place.
    #[inline]
    pub fn axpy(dst: &mut [f32], alpha: f32, src: &[f32]) {
        let n = dst.len().min(src.len());
        #[cfg(target_arch = "aarch64")]
        {
            if n >= 16 {
                // SAFETY: NEON is always available on aarch64 and slices have length `n`.
                unsafe { axpy_neon(&mut dst[..n], alpha, &src[..n]) };
                return;
            }
        }
        axpy_scalar(&mut dst[..n], alpha, &src[..n]);
    }

    /// Pure scalar dot product used as reference and fallback.
    #[inline]
    pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
        let mut s0 = 0.0_f32;
        let mut s1 = 0.0_f32;
        let mut s2 = 0.0_f32;
        let mut s3 = 0.0_f32;
        let chunks = a.len() / 4;
        for c in 0..chunks {
            let i = c * 4;
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for i in (chunks * 4)..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }

    /// Pure scalar AXPY used as reference and fallback.
    #[inline]
    pub fn axpy_scalar(dst: &mut [f32], alpha: f32, src: &[f32]) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += alpha * s;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
        use std::arch::aarch64::{vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut i = 0;
        let n = a.len();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`, so all four 4-lane loads are in-bounds.
            unsafe {
                let a0 = vld1q_f32(a.as_ptr().add(i));
                let b0 = vld1q_f32(b.as_ptr().add(i));
                acc0 = vfmaq_f32(acc0, a0, b0);

                let a1 = vld1q_f32(a.as_ptr().add(i + 4));
                let b1 = vld1q_f32(b.as_ptr().add(i + 4));
                acc1 = vfmaq_f32(acc1, a1, b1);

                let a2 = vld1q_f32(a.as_ptr().add(i + 8));
                let b2 = vld1q_f32(b.as_ptr().add(i + 8));
                acc2 = vfmaq_f32(acc2, a2, b2);

                let a3 = vld1q_f32(a.as_ptr().add(i + 12));
                let b3 = vld1q_f32(b.as_ptr().add(i + 12));
                acc3 = vfmaq_f32(acc3, a3, b3);
            }
            i += 16;
        }
        let mut total = vaddvq_f32(acc0) + vaddvq_f32(acc1) + vaddvq_f32(acc2) + vaddvq_f32(acc3);
        while i < n {
            total += a[i] * b[i];
            i += 1;
        }
        total
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn axpy_neon(dst: &mut [f32], alpha: f32, src: &[f32]) {
        use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
        let va = vdupq_n_f32(alpha);
        let mut i = 0;
        let n = dst.len();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`, so all loads and stores are in-bounds.
            unsafe {
                let d0 = vld1q_f32(dst.as_ptr().add(i));
                let s0 = vld1q_f32(src.as_ptr().add(i));
                vst1q_f32(dst.as_mut_ptr().add(i), vfmaq_f32(d0, s0, va));

                let d1 = vld1q_f32(dst.as_ptr().add(i + 4));
                let s1 = vld1q_f32(src.as_ptr().add(i + 4));
                vst1q_f32(dst.as_mut_ptr().add(i + 4), vfmaq_f32(d1, s1, va));

                let d2 = vld1q_f32(dst.as_ptr().add(i + 8));
                let s2 = vld1q_f32(src.as_ptr().add(i + 8));
                vst1q_f32(dst.as_mut_ptr().add(i + 8), vfmaq_f32(d2, s2, va));

                let d3 = vld1q_f32(dst.as_ptr().add(i + 12));
                let s3 = vld1q_f32(src.as_ptr().add(i + 12));
                vst1q_f32(dst.as_mut_ptr().add(i + 12), vfmaq_f32(d3, s3, va));
            }
            i += 16;
        }
        while i < n {
            dst[i] += alpha * src[i];
            i += 1;
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::{
            _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps,
        };
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::{
            _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps,
        };
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        let n = a.len();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`, unaligned loads are valid for arbitrary slice alignment.
            unsafe {
                let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
                let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(a0, b0));

                let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
                let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(a1, b1));
            }
            i += 16;
        }
        let sum_vec = _mm256_add_ps(acc0, acc1);
        let mut buf = [0.0_f32; 8];
        // SAFETY: `buf` has 8 elements matching 256-bit float register.
        unsafe {
            _mm256_storeu_ps(buf.as_mut_ptr(), sum_vec);
        }
        let mut total: f32 = buf.iter().sum();
        while i < n {
            total += a[i] * b[i];
            i += 1;
        }
        total
    }
}

pub use inner::{axpy, axpy_scalar, dot, dot_scalar};

/// Computes squared L2 norm of a slice.
#[inline]
pub fn norm_sq(a: &[f32]) -> f32 {
    dot(a, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_matches_scalar_parity() {
        for &len in &[16_usize, 32, 64, 128, 73] {
            let a: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.137).sin()).collect();
            let b: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.291).cos()).collect();
            let d_simd = dot(&a, &b);
            let d_ref = dot_scalar(&a, &b);
            assert!(
                (d_simd - d_ref).abs() < 1e-5,
                "dot mismatch for len={len}: simd={d_simd} ref={d_ref}"
            );

            let mut dst_simd = a.clone();
            let mut dst_ref = a.clone();
            axpy(&mut dst_simd, -0.375, &b);
            axpy_scalar(&mut dst_ref, -0.375, &b);
            for (x, y) in dst_simd.iter().zip(dst_ref.iter()) {
                assert!(
                    (x - y).abs() < 1e-5,
                    "axpy mismatch for len={len}: simd={x} ref={y}"
                );
            }
        }
    }
}
