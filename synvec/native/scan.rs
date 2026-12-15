//! Quét chỉ mục của SynVec trên CPU. Cho ra đúng các số nguyên như nhân trên card và như đường NumPy.
//!
//! Chỉ mục xếp theo cột: từ `w` của hàng `i` nằm ở `codes[w * pitch + i]`. Hai việc:
//!   - `synvec_scan`: ghi điểm của mọi hàng, câu `j` hàng `i` vào `out[j * out_pitch + i]`;
//!   - `synvec_select`: chấm, lọc theo cột rồi chỉ giữ các hàng tốt nhất của mỗi câu, không dựng mảng điểm.
//! Tập lệnh được chọn lúc chạy: AVX-VNNI, rồi AVX2; máy khác (kể cả ARM) dùng vòng lặp thường.
//! Các hàm đều chạy trên đúng một luồng và không dùng chung gì, nên gọi song song trên các khoảng hàng khác nhau được.

use std::sync::atomic::{AtomicI32, Ordering};

/// Số hàng cộng dồn một lượt: bộ cộng nằm gọn trong bộ nhớ đệm, mỗi cột đọc liền mạch.
const CHUNK: usize = 4096;
/// Điểm của hàng bị loại; mọi điểm thật đều lớn hơn (bằng `LOWEST` trong kernels.py).
const LOWEST: i32 = -i32::MAX;

const SCALAR: i32 = 0; // 1: AVX2
const VNNI: i32 = 2;

static LIMIT: AtomicI32 = AtomicI32::new(VNNI);

#[cfg(target_arch = "x86_64")]
fn detected() -> i32 {
    const AVX2: i32 = 1;
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt")) {
        SCALAR
    } else if is_x86_feature_detected!("avxvnni") {
        VNNI
    } else {
        AVX2
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detected() -> i32 {
    SCALAR
}

fn level() -> i32 {
    detected().min(LIMIT.load(Ordering::Relaxed))
}

/// Đặt trần tập lệnh (0: vòng lặp thường, 1: AVX2, 2: AVX-VNNI; âm: giữ nguyên) và trả về mức đang dùng.
/// Chỉ để kiểm thử và đo: mức nào cũng cho cùng kết quả.
#[no_mangle]
pub extern "C" fn synvec_isa(limit: i32) -> i32 {
    if limit >= 0 {
        LIMIT.store(limit, Ordering::Relaxed);
    }
    level()
}

struct Index<'a> {
    codes: *const u32,
    pitch: usize,
    words: usize,
    queries: &'a [u32], // [nq, words]: mỗi từ gói như mã của hàng
    nq: usize,
    hamming: bool,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    level: i32, // mức tập lệnh (SCALAR, AVX2, VNNI)
}

#[inline(always)]
fn dot_word(x: u32, q: u32) -> i32 {
    let (x, q) = (x.to_le_bytes(), q.to_le_bytes());
    (0..4).map(|b| (x[b] as i8 as i32) * (q[b] as i8 as i32)).sum()
}

/// Cộng cột `col` (từ câu hỏi `q`) vào `acc` bằng vòng lặp thường: cộng tích int8 hoặc trừ số bit khác nhau.
#[inline(always)]
fn add_column(acc: &mut [i32], col: &[u32], q: u32, hamming: bool) {
    if hamming {
        for (a, &x) in acc.iter_mut().zip(col) {
            *a -= (x ^ q).count_ones() as i32;
        }
    } else {
        for (a, &x) in acc.iter_mut().zip(col) {
            *a += dot_word(x, q);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::VNNI;
    use std::arch::x86_64::*;

    /// Số cột đọc xen nhau: nhiều luồng đọc cùng lúc nên bộ nhớ kéo dữ liệu về kịp hơn, bộ cộng cũng ít phải nạp lại.
    const GROUP: usize = 4;
    /// Đọc trước từng này từ (4 byte) trên mỗi cột.
    const AHEAD: usize = 128;

    /// Cộng `N` cột liền nhau vào `acc` cho `n` hàng (n chia hết cho 16). `flip` (đường VNNI): đổi x sang u8 = x + 128
    /// để dùng vpdpbusd (u8 x s8, cộng thẳng vào int32, không bão hoà); phần thừa 128 * tổng(q) đã trừ sẵn trong acc.
    /// Đường AVX2: |x| * dấu(x) q; |q| <= 127 nên tổng từng cặp (<= 32512) không bão hoà int16.
    macro_rules! dot_columns {
        ($name:ident, $features:literal, $prepare:expr, $add:expr) => {
            #[target_feature(enable = $features)]
            pub unsafe fn $name<const N: usize>(
                col: [*const u32; N], q: [u32; N], n: usize, acc: *mut i32, prefetch: bool,
            ) {
                let prepare = $prepare;
                let add = $add;
                let qv = q.map(|w| _mm256_set1_epi32(w as i32));
                let mut i = 0;
                while i < n {
                    let low = acc.add(i) as *mut __m256i;
                    let high = acc.add(i + 8) as *mut __m256i;
                    let (mut a, mut b) = (_mm256_loadu_si256(low), _mm256_loadu_si256(high));
                    for k in 0..N {
                        if prefetch {
                            _mm_prefetch::<_MM_HINT_T0>(col[k].wrapping_add(i + AHEAD) as *const i8);
                        }
                        let x = _mm256_loadu_si256(col[k].add(i) as *const __m256i);
                        let y = _mm256_loadu_si256(col[k].add(i + 8) as *const __m256i);
                        a = add(a, prepare(x), x, qv[k]);
                        b = add(b, prepare(y), y, qv[k]);
                    }
                    _mm256_storeu_si256(low, a);
                    _mm256_storeu_si256(high, b);
                    i += 16;
                }
            }
        };
    }

    dot_columns!(
        dot_avx2,
        "avx2",
        |x| _mm256_abs_epi8(x),
        |acc, abs, x, q| {
            let pairs = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(q, x));
            _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
        }
    );
    dot_columns!(
        dot_vnni,
        "avx2,avxvnni",
        |x| _mm256_xor_si256(x, _mm256_set1_epi8(-128)),
        |acc, flipped, _x, q| _mm256_dpbusd_avx_epi32(acc, flipped, q)
    );

    pub unsafe fn dot<const N: usize>(level: i32, col: [*const u32; N], q: [u32; N], n: usize, acc: *mut i32,
                                      prefetch: bool) {
        if level == VNNI {
            dot_vnni::<N>(col, q, n, acc, prefetch)
        } else {
            dot_avx2::<N>(col, q, n, acc, prefetch)
        }
    }

    /// Phần nguyên khối 16 hàng của một khúc: mỗi nhóm cột nạp một lần, dùng cho mọi câu.
    pub unsafe fn dot_chunk(s: &super::Index, lo: usize, n: usize, acc: &mut [i32]) {
        let col = |w: usize| s.codes.add(w * s.pitch + lo);
        let mut w = 0;
        while w < s.words {
            let width = if w + GROUP <= s.words { GROUP } else { 1 };
            for j in 0..s.nq {
                let q = &s.queries[j * s.words + w..][..width];
                let acc = acc.as_mut_ptr().add(j * super::CHUNK);
                if width == GROUP {
                    let columns: [_; GROUP] = std::array::from_fn(|k| col(w + k));
                    dot::<GROUP>(s.level, columns, std::array::from_fn(|k| q[k]), n, acc, j == 0);
                } else {
                    dot::<1>(s.level, [col(w)], [q[0]], n, acc, j == 0);
                }
            }
            w += width;
        }
    }

    #[target_feature(enable = "avx2,popcnt")]
    pub unsafe fn hamming_chunk(s: &super::Index, lo: usize, n: usize, acc: &mut [i32]) {
        super::scalar_chunk(s, lo, 0, n, acc); // trình dịch tự vector hoá count_ones khi được phép dùng AVX2
    }
}

/// Cộng hàng `from..n` của khúc bắt đầu ở `lo` bằng vòng lặp thường, vào `acc[j * CHUNK..]` của từng câu.
#[inline(always)]
unsafe fn scalar_chunk(s: &Index, lo: usize, from: usize, n: usize, acc: &mut [i32]) {
    for j in 0..s.nq {
        let q = &s.queries[j * s.words..(j + 1) * s.words];
        let acc = &mut acc[j * CHUNK + from..j * CHUNK + n];
        for (w, &qw) in q.iter().enumerate() {
            let col = std::slice::from_raw_parts(s.codes.add(w * s.pitch + lo + from), n - from);
            add_column(acc, col, qw, s.hamming);
        }
    }
}

/// Điểm của hàng `lo..lo + n` (n <= CHUNK) cho mọi câu, ghi vào `acc[j * CHUNK + i]`.
unsafe fn score_chunk(s: &Index, lo: usize, n: usize, acc: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    if s.level > SCALAR {
        if s.hamming {
            for j in 0..s.nq {
                acc[j * CHUNK..][..n].fill(0);
            }
            x86::hamming_chunk(s, lo, n, acc);
        } else {
            let whole = n / 16 * 16;
            for j in 0..s.nq {
                let q = &s.queries[j * s.words..(j + 1) * s.words];
                let offset = if s.level == VNNI {
                    -128 * q.iter().flat_map(|w| w.to_le_bytes()).map(|b| b as i8 as i32).sum::<i32>()
                } else {
                    0
                };
                acc[j * CHUNK..][..whole].fill(offset);
                acc[j * CHUNK + whole..j * CHUNK + n].fill(0);
            }
            x86::dot_chunk(s, lo, whole, acc);
            scalar_chunk(s, lo, whole, n, acc);
        }
        return;
    }
    for j in 0..s.nq {
        acc[j * CHUNK..][..n].fill(0);
    }
    scalar_chunk(s, lo, 0, n, acc);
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
    let s = Index { codes, pitch, words, queries, nq, hamming: hamming != 0, level: level() };
    let mut acc = vec![0i32; nq * CHUNK];
    let mut lo = first;
    while lo < end {
        let n = CHUNK.min(end - lo);
        score_chunk(&s, lo, n, &mut acc);
        for j in 0..nq {
            std::ptr::copy_nonoverlapping(acc.as_ptr().add(j * CHUNK), out.add(j * out_pitch + lo), n);
        }
        lo += n;
    }
}

/// Các hàng tốt nhất đã gặp của một câu: luôn chứa mọi hàng có điểm >= điểm lớn thứ `c` (kể cả hoà).
struct Top {
    c: usize,
    floor: i32, // hàng dưới mức này chắc chắn không nằm trong c hàng đầu
    limit: usize,
    rows: Vec<i32>,
    scores: Vec<i32>,
}

impl Top {
    fn new(c: usize) -> Top {
        let limit = c.saturating_mul(2).saturating_add(64);
        Top { c, floor: LOWEST + 1, limit, rows: Vec::new(), scores: Vec::new() }
    }

    #[inline(always)]
    fn offer(&mut self, first: usize, scores: &[i32]) {
        for (i, &score) in scores.iter().enumerate() {
            if score >= self.floor {
                self.rows.push((first + i) as i32);
                self.scores.push(score);
                if self.scores.len() >= self.limit {
                    self.shrink();
                }
            }
        }
    }

    /// Nâng mức sàn lên điểm lớn thứ c đang giữ và bỏ hàng dưới mức đó; thứ tự hàng không đổi.
    fn shrink(&mut self) {
        if self.scores.len() > self.c {
            let mut order = self.scores.clone();
            let at = order.len() - self.c;
            self.floor = *order.select_nth_unstable(at).1;
            let mut kept = 0;
            for i in 0..self.scores.len() {
                if self.scores[i] >= self.floor {
                    self.rows[kept] = self.rows[i];
                    self.scores[kept] = self.scores[i];
                    kept += 1;
                }
            }
            self.rows.truncate(kept);
            self.scores.truncate(kept);
        }
        // hoà quá nhiều thì không bỏ được: nới ngưỡng để không xếp lại liên tục
        self.limit = self.limit.max(self.scores.len().saturating_mul(2));
    }
}

/// Đánh dấu hàng `lo..lo + n` thoả bộ lọc của một câu. `bounds`: [ncols, 2] (thấp, cao); `drop`: null, hoặc một byte
/// mỗi hàng, khác 0 là bỏ (phần bộ lọc mà `bounds` không diễn tả được).
unsafe fn mark(cols: *const i32, col_pitch: usize, bounds: &[i32], drop: *const u8, lo: usize, pass: &mut [bool]) {
    pass.fill(true);
    if !drop.is_null() {
        let skip = std::slice::from_raw_parts(drop.add(lo), pass.len());
        for (p, &x) in pass.iter_mut().zip(skip) {
            *p = x == 0;
        }
    }
    for (c, pair) in bounds.chunks_exact(2).enumerate() {
        let (low, high) = (pair[0], pair[1]);
        if low > i32::MIN || high < i32::MAX {
            let col = std::slice::from_raw_parts(cols.add(c * col_pitch + lo), pass.len());
            for (p, &x) in pass.iter_mut().zip(col) {
                *p &= (x >= low) & (x <= high);
            }
        }
    }
}

/// Trong hàng `first..end`, với mỗi câu j: ghi mọi hàng thoả bộ lọc có điểm >= điểm lớn thứ `c[j]` (ít hơn `c[j]` hàng
/// thoả thì ghi hết) vào `out_rows` / `out_scores`, từ ô `j * out_pitch + first`, hàng tăng dần; số hàng vào `counts[j]`.
/// Ít hơn hoặc bằng `end - first` hàng mỗi câu nên các khoảng hàng không chồng lên nhau ghi được vào cùng hai mảng.
///
/// # Safety
/// Như `synvec_scan`; `cols` có `ncols` cột, mỗi cột `col_pitch >= end` phần tử; `bounds` có `nq * ncols * 2` phần tử;
/// `drop`, `c` và `counts` có `nq` phần tử, mỗi `drop[j]` null hoặc trỏ tới ít nhất `end` byte, mọi `c[j] >= 1`; `out_rows`, `out_scores` có `nq * out_pitch` phần tử,
/// `out_pitch >= end`, `end <= i32::MAX`.
#[no_mangle]
pub unsafe extern "C" fn synvec_select(
    codes: *const u32,
    pitch: usize,
    words: usize,
    queries: *const u32,
    nq: usize,
    cols: *const i32,
    col_pitch: usize,
    ncols: usize,
    bounds: *const i32,
    drop: *const *const u8,
    c: *const u64,
    first: usize,
    end: usize,
    hamming: i32,
    out_rows: *mut i32,
    out_scores: *mut i32,
    out_pitch: usize,
    counts: *mut u64,
) {
    let queries = std::slice::from_raw_parts(queries, nq * words);
    let s = Index { codes, pitch, words, queries, nq, hamming: hamming != 0, level: level() };
    let bounds = std::slice::from_raw_parts(bounds, nq * ncols * 2);
    let drop = std::slice::from_raw_parts(drop, nq);
    let mut top: Vec<Top> = std::slice::from_raw_parts(c, nq).iter().map(|&c| Top::new(c as usize)).collect();
    let mut acc = vec![0i32; nq * CHUNK];
    let mut pass = vec![false; nq * CHUNK];
    let mut lo = first;
    while lo < end {
        let n = CHUNK.min(end - lo);
        let mut any = false;
        for j in 0..nq {
            let pass = &mut pass[j * CHUNK..][..n];
            mark(cols, col_pitch, &bounds[j * ncols * 2..][..ncols * 2], drop[j], lo, pass);
            any |= pass.contains(&true);
        }
        if any {
            score_chunk(&s, lo, n, &mut acc);
            for (j, top) in top.iter_mut().enumerate() {
                let scores = &mut acc[j * CHUNK..][..n];
                for (score, &ok) in scores.iter_mut().zip(&pass[j * CHUNK..][..n]) {
                    *score = if ok { *score } else { LOWEST };
                }
                top.offer(lo, scores);
            }
        }
        lo += n;
    }
    for (j, top) in top.iter_mut().enumerate() {
        top.shrink();
        let n = top.rows.len();
        std::ptr::copy_nonoverlapping(top.rows.as_ptr(), out_rows.add(j * out_pitch + first), n);
        std::ptr::copy_nonoverlapping(top.scores.as_ptr(), out_scores.add(j * out_pitch + first), n);
        *counts.add(j) = n as u64;
    }
}
