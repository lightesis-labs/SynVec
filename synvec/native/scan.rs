//! Quét chỉ mục của SynVec trên CPU. Cho ra đúng các số nguyên như nhân trên card và như đường NumPy.
//!
//! Chỉ mục xếp theo cột: từ `w` của hàng `i` nằm ở `codes[w * pitch + i]`. Kết quả câu `j` của hàng `i` ghi vào
//! `out[j * out_pitch + i]`. Bản AVX2 được chọn lúc chạy; máy khác (kể cả ARM) dùng vòng lặp thường.

const CHUNK: usize = 2048; // số hàng cộng dồn một lượt: bộ cộng nằm gọn trong bộ nhớ đệm, mỗi cột đọc liền mạch

struct Scan<'a> {
    codes: *const u32,
    pitch: usize,
    words: usize,
    queries: &'a [u32], // [nq, words]: mỗi từ gói như mã của hàng
    nq: usize,
    out: *mut i32,
    out_pitch: usize,
}

#[inline(always)]
fn dot_word(x: u32, q: u32) -> i32 {
    let (x, q) = (x.to_le_bytes(), q.to_le_bytes());
    (0..4).map(|b| (x[b] as i8 as i32) * (q[b] as i8 as i32)).sum()
}

/// Điểm của hàng `first..end` bằng vòng lặp thường: cộng (tích int8) hoặc trừ (số bit khác nhau).
#[inline(always)]
unsafe fn scalar(s: &Scan, hamming: bool, first: usize, end: usize) {
    for j in 0..s.nq {
        let out = s.out.add(j * s.out_pitch);
        let q = &s.queries[j * s.words..(j + 1) * s.words];
        let mut lo = first;
        while lo < end {
            let n = CHUNK.min(end - lo);
            let mut acc = [0i32; CHUNK];
            for (w, &qw) in q.iter().enumerate() {
                let col = std::slice::from_raw_parts(s.codes.add(w * s.pitch + lo), n);
                if hamming {
                    for (a, &x) in acc.iter_mut().zip(col) {
                        *a -= (x ^ qw).count_ones() as i32;
                    }
                } else {
                    for (a, &x) in acc.iter_mut().zip(col) {
                        *a += dot_word(x, qw);
                    }
                }
            }
            std::ptr::copy_nonoverlapping(acc.as_ptr(), out.add(lo), n);
            lo += n;
        }
    }
}

/// Tích int8: 8 hàng một lệnh. |x|, |q| <= 127 nên tổng từng cặp (<= 32258) không bão hoà int16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(s: &Scan, first: usize, end: usize) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let whole = first + (end - first) / 8 * 8;
    let mut lo = first;
    while lo < whole {
        let n = CHUNK.min(whole - lo);
        for j in 0..s.nq {
            let mut acc = [0i32; CHUNK];
            for w in 0..s.words {
                let q = _mm256_set1_epi32(s.queries[j * s.words + w] as i32);
                let col = s.codes.add(w * s.pitch + lo);
                for i in (0..n).step_by(8) {
                    let x = _mm256_loadu_si256(col.add(i) as *const __m256i);
                    let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(q, x));
                    let slot = acc.as_mut_ptr().add(i) as *mut __m256i;
                    _mm256_storeu_si256(slot, _mm256_add_epi32(_mm256_loadu_si256(slot), _mm256_madd_epi16(pairs, ones)));
                }
            }
            std::ptr::copy_nonoverlapping(acc.as_ptr(), s.out.add(j * s.out_pitch + lo), n);
        }
        lo += n;
    }
    scalar(s, false, whole, end);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn hamming_avx2(s: &Scan, first: usize, end: usize) {
    scalar(s, true, first, end); // trình dịch tự vector hoá count_ones khi được phép dùng AVX2
}

/// Chấm hàng `first..end` cho `nq` câu. `hamming` != 0: điểm = -(số bit khác nhau); 0: tích vô hướng int8.
///
/// # Safety
/// `codes` phải có `words` cột, mỗi cột `pitch >= end` phần tử; `queries` có `nq * words` phần tử; `out` có `nq`
/// hàng, mỗi hàng `out_pitch >= end` phần tử.
#[no_mangle]
pub unsafe extern "C" fn synvec_scan(
    codes: *const u32,
    pitch: usize,
    words: usize,
    queries: *const u32,
    nq: usize,
    out: *mut i32,
    out_pitch: usize,
    first: usize,
    end: usize,
    hamming: i32,
) {
    let queries = std::slice::from_raw_parts(queries, nq * words);
    let s = Scan { codes, pitch, words, queries, nq, out, out_pitch };
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
        if hamming != 0 {
            hamming_avx2(&s, first, end)
        } else {
            dot_avx2(&s, first, end)
        }
        return;
    }
    scalar(&s, hamming != 0, first, end)
}
