use cubecl::{self as cubecl, cube, prelude::*};

/// The first channels of pairs `(a, b)` turned by `(cos, sin)`: `a · cos − b · sin`, in `f32`,
/// rounded once into the element. Each lane is a pair of its own.
#[cube(harness)]
pub fn turned_first<E: Float, N: Size>(
    a: Vector<E, N>,
    b: Vector<E, N>,
    cos: Vector<E, N>,
    sin: Vector<E, N>,
) -> Vector<E, N> {
    let (a, b) = (
        Vector::<f32, N>::cast_from(a),
        Vector::<f32, N>::cast_from(b),
    );
    let (cos, sin) = (
        Vector::<f32, N>::cast_from(cos),
        Vector::<f32, N>::cast_from(sin),
    );
    Vector::cast_from(a * cos - b * sin)
}

/// The second channels of pairs `(a, b)` turned by `(cos, sin)`: `b · cos + a · sin`, in `f32`,
/// rounded once into the element.
#[cube(harness)]
pub fn turned_second<E: Float, N: Size>(
    a: Vector<E, N>,
    b: Vector<E, N>,
    cos: Vector<E, N>,
    sin: Vector<E, N>,
) -> Vector<E, N> {
    let (a, b) = (
        Vector::<f32, N>::cast_from(a),
        Vector::<f32, N>::cast_from(b),
    );
    let (cos, sin) = (
        Vector::<f32, N>::cast_from(cos),
        Vector::<f32, N>::cast_from(sin),
    );
    Vector::cast_from(b * cos + a * sin)
}

/// A line of `pairs` neighbouring pairs, `[a₀, b₀, a₁, b₁, …]`, each turned in `f32` by the lane of
/// `cos` and `sin` its pair takes, counted from `first`: pair `k` of the line by lane `first + k`.
/// The lanes are walked one at a time, so a line's pairs need no shuffle across it.
///
/// # Assumptions
///
/// The line holds `pairs` whole pairs, `N = 2 · pairs`, and `first + pairs` lanes fit the tables'
/// line.
#[cube]
pub fn turned_neighbours<E: Float, N: Size>(
    x: Vector<E, N>,
    cos: Vector<E, N>,
    sin: Vector<E, N>,
    #[comptime] pairs: usize,
    #[comptime] first: usize,
) -> Vector<E, N> {
    let mut out = Vector::<E, N>::empty();
    #[unroll]
    for pair in 0..pairs {
        let a = f32::cast_from(x.extract(2 * pair));
        let b = f32::cast_from(x.extract(2 * pair + 1));
        let c = f32::cast_from(cos.extract(first + pair));
        let s = f32::cast_from(sin.extract(first + pair));
        out.insert(2 * pair, E::cast_from(a * c - b * s));
        out.insert(2 * pair + 1, E::cast_from(b * c + a * s));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;
    use half::f16;

    /// Each lane is turned in `f32` and rounded once into the element: within one `f16` step of
    /// the `f32` rotation, every lane its own pair.
    #[test]
    fn pairs_turn_in_f32_each_lane_its_own() {
        let a = [1.0f32, -0.5, 3.0, 0.25];
        let b = [2.0f32, 1.5, -1.0, -4.0];
        let angle = [0.0f32, 0.5, 1.0, 3.0];
        let halves = |values: [f32; 4]| values.map(f16::from_f32);
        let (cos, sin) = (angle.map(f32::cos), angle.map(f32::sin));

        let first = turned_first::harness::<TestRuntime, f16, Const<4>>(
            &halves(a),
            &halves(b),
            &halves(cos),
            &halves(sin),
        );
        let second = turned_second::harness::<TestRuntime, f16, Const<4>>(
            &halves(a),
            &halves(b),
            &halves(cos),
            &halves(sin),
        );

        let rounded = |value: f32| f16::from_f32(value).to_f32();
        for lane in 0..4 {
            let (c, s) = (rounded(cos[lane]), rounded(sin[lane]));
            let (a, b) = (rounded(a[lane]), rounded(b[lane]));
            for (out, expected) in [(first[lane], a * c - b * s), (second[lane], b * c + a * s)] {
                let step = f16::EPSILON.to_f32() * expected.abs().max(1.0);
                assert!(
                    (out.to_f32() - expected).abs() <= step,
                    "lane {lane}: {out} against {expected}"
                );
            }
        }
    }
}
