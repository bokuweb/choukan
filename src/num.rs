//! 数の丸めや組み合わせなど、どこでも使う計算。

pub type P = (f64, f64);

pub fn dist(a: P, b: P) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// 小数第n位までに丸める。10倍して丸めると境目で1つずれるので、十進の表記で丸める。
pub fn round(x: f64, n: usize) -> f64 {
    let r: f64 = format!("{x:.n$}").parse().unwrap_or(x);
    if r == 0.0 { 0.0 } else { r }
}

/// 最も近い整数。ちょうど中間なら偶数
pub fn whole(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// key が最も小さいもの。同じなら先のもの
pub fn least<T, K: PartialOrd>(items: impl IntoIterator<Item = T>, key: impl Fn(&T) -> K) -> Option<T> {
    let mut best: Option<(K, T)> = None;
    for x in items {
        let k = key(&x);
        if best.as_ref().is_none_or(|(b, _)| k < *b) {
            best = Some((k, x));
        }
    }
    best.map(|b| b.1)
}

/// key が最も大きいもの。同じなら先のもの
pub fn most<T, K: PartialOrd>(items: impl IntoIterator<Item = T>, key: impl Fn(&T) -> K) -> Option<T> {
    let mut best: Option<(K, T)> = None;
    for x in items {
        let k = key(&x);
        if best.as_ref().is_none_or(|(b, _)| k > *b) {
            best = Some((k, x));
        }
    }
    best.map(|b| b.1)
}

pub fn lowest(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().fold(f64::INFINITY, f64::min)
}

pub fn highest(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

/// 中央値。空なら NaN
pub fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// 行と列を1対1で組み合わせ、cost の合計が最小になる (行, 列) を行の順に返す。多い方は余る。
pub fn assign(cost: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let (rows, cols) = (cost.len(), cost.first().map_or(0, Vec::len));
    if rows == 0 || cols == 0 {
        return vec![];
    }
    if cols < rows {
        let turned: Vec<Vec<f64>> = (0..cols).map(|j| cost.iter().map(|r| r[j]).collect()).collect();
        let mut out: Vec<_> = assign(&turned).into_iter().map(|(a, b)| (b, a)).collect();
        out.sort();
        return out;
    }
    const NONE: usize = usize::MAX;
    let (mut u, mut v) = (vec![0.0; rows], vec![0.0; cols]);
    let (mut of_row, mut of_col) = (vec![NONE; rows], vec![NONE; cols]);
    for row in 0..rows {
        let (mut short, mut path) = (vec![f64::INFINITY; cols], vec![NONE; cols]);
        let (mut row_seen, mut col_seen) = (vec![false; rows], vec![false; cols]);
        let mut rest: Vec<usize> = (0..cols).rev().collect();
        let (mut i, mut low) = (row, 0.0);
        let sink = loop {
            row_seen[i] = true;
            let (mut at, mut best) = (NONE, f64::INFINITY);
            for (n, &j) in rest.iter().enumerate() {
                let r = low + cost[i][j] - u[i] - v[j];
                if r < short[j] {
                    (path[j], short[j]) = (i, r);
                }
                if short[j] < best || (short[j] == best && of_col[j] == NONE) {
                    (best, at) = (short[j], n);
                }
            }
            if at == NONE {
                return vec![]; // どう組んでも無限大になる
            }
            low = best;
            let j = rest.swap_remove(at);
            col_seen[j] = true;
            if of_col[j] == NONE {
                break j;
            }
            i = of_col[j];
        };
        u[row] += low;
        for i in 0..rows {
            if row_seen[i] && i != row {
                u[i] += low - short[of_row[i]];
            }
        }
        for j in 0..cols {
            if col_seen[j] {
                v[j] -= low - short[j];
            }
        }
        let mut j = sink;
        loop {
            let i = path[j];
            of_col[j] = i;
            std::mem::swap(&mut of_row[i], &mut j);
            if i == row {
                break;
            }
        }
    }
    of_row.into_iter().enumerate().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_on_the_decimal_value() {
        assert_eq!((round(2.675, 2), round(0.125, 2), round(-0.001, 2)), (2.67, 0.12, 0.0));
        assert_eq!((whole(2.5), whole(3.5)), (2, 4));
    }

    #[test]
    fn assignment_is_the_cheapest_even_when_not_square() {
        let cost = vec![vec![4.0, 1.0, 3.0], vec![2.0, 0.0, 5.0]];
        assert_eq!(assign(&cost), [(0, 1), (1, 0)]);
        let tall: Vec<Vec<f64>> = (0..3).map(|j| cost.iter().map(|r| r[j]).collect()).collect();
        assert_eq!(assign(&tall), [(0, 1), (1, 0)]);
    }
}
