//! Which kernels race a call ([`AttentionRace`]).

use crate::kernels::{
    AttentionKernel, AttentionKey, AttentionRoutineProblem, QueryDimension, QueryLayout,
};

/// The kind of call a measurement races, and the kernels it races: a single query of dense
/// queries, any other call, or a call whose own keys are appended past its cache, which only the
/// partial routines serve. Queries lying end to end race as many, whatever their count.
///
/// # Guarantees
///
/// A problem and its key race alike: [`from_key`](Self::from_key) of the key
/// [`AttentionKey::at_depth`] builds from a problem is [`from_problem`](Self::from_problem) of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionRace {
    /// One query a sequence, dense: a decode step.
    OneQuery,
    /// Several queries a sequence, or queries end to end.
    ManyQueries,
    /// Any queries whose own keys and values follow the cache's
    /// ([`AppendedKeys`](crate::kernels::AppendedKeys)): the split-keys merge alone attends them,
    /// after a partial routine.
    AppendedKeys,
}

impl AttentionRace {
    /// The race of the call `key` describes.
    pub fn from_key(key: &AttentionKey) -> Self {
        if key.appended {
            return Self::AppendedKeys;
        }
        match (key.query_layout, key.query_count) {
            (QueryLayout::Dense { .. }, 1) => Self::OneQuery,
            _ => Self::ManyQueries,
        }
    }

    /// The race of `problem`'s call: a group's heads read along the queries are one query.
    pub fn from_problem(problem: &AttentionRoutineProblem) -> Self {
        if problem.appended.is_some() {
            return Self::AppendedKeys;
        }
        match (problem.queries, problem.query_count) {
            (
                QueryLayout::Dense {
                    dimension: QueryDimension::GroupHeads,
                },
                _,
            )
            | (
                QueryLayout::Dense {
                    dimension: QueryDimension::Positions,
                },
                1,
            ) => Self::OneQuery,
            _ => Self::ManyQueries,
        }
    }

    /// The kernel a rule runs first in this race.
    pub fn lead(self) -> AttentionKernel {
        match self {
            Self::OneQuery => AttentionKernel::HypercubeLastArrivalShuffle,
            Self::ManyQueries => AttentionKernel::CubeStaged,
            Self::AppendedKeys => AttentionKernel::HypercubeShufflePartial,
        }
    }

    /// The kernels this race measures, the unit routine first where it serves the race.
    pub fn kernels(self) -> &'static [AttentionKernel] {
        match self {
            Self::OneQuery => &[
                AttentionKernel::Unit,
                AttentionKernel::HypercubeLastArrivalShuffle,
                AttentionKernel::HypercubeShufflePartial,
                AttentionKernel::HypercubeFragmentPartial,
            ],
            Self::ManyQueries => &[
                AttentionKernel::Unit,
                AttentionKernel::CubeStaged,
                AttentionKernel::CubeShuffle,
            ],
            Self::AppendedKeys => &[
                AttentionKernel::HypercubeShufflePartial,
                AttentionKernel::HypercubeFragmentPartial,
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{AppendedKeys, AttentionScoring, AttentionVisibility, ScoreScale};
    use cubecl::ir::{ElemType, FloatKind};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn scoring() -> AttentionScoring {
        AttentionScoring {
            visibility: AttentionVisibility::Attended,
            scale: ScoreScale::Standard,
        }
    }

    /// Queries end to end race as many, one a sequence or not, read off the key or the problem.
    #[test]
    fn end_to_end_queries_race_many_queries() {
        let problem = AttentionRoutineProblem {
            queries: QueryLayout::EndToEnd { total_count: 4 },
            ..AttentionRoutineProblem::dense((4, 8, 2), (1, 256), (64, 64), F16)
        };
        assert_eq!(
            AttentionRace::from_problem(&problem),
            AttentionRace::ManyQueries
        );
        let key = AttentionKey::at_depth(&problem, scoring(), false, 256);
        assert_eq!(AttentionRace::from_key(&key), AttentionRace::ManyQueries);
    }

    /// Queries whose own keys follow the cache's race apart, one or many, off the key or the
    /// problem: only the partial routines serve them.
    #[test]
    fn appended_keys_race_apart() {
        for queries in [1, 13] {
            let problem = AttentionRoutineProblem {
                appended: Some(AppendedKeys { causal: true }),
                ..AttentionRoutineProblem::dense((1, 8, 2), (queries, 256), (64, 64), F16)
            };
            assert_eq!(
                AttentionRace::from_problem(&problem),
                AttentionRace::AppendedKeys
            );
            let key = AttentionKey::at_depth(&problem, scoring(), false, 256);
            assert_eq!(AttentionRace::from_key(&key), AttentionRace::AppendedKeys);
        }
    }

    /// A dense single query races one query, its group read along the queries or not.
    #[test]
    fn a_dense_single_query_races_one_query() {
        let positions = AttentionRoutineProblem::dense((1, 8, 2), (1, 256), (64, 64), F16);
        let group_heads = AttentionRoutineProblem {
            group_count: 1,
            query_count: 4,
            queries: QueryLayout::Dense {
                dimension: QueryDimension::GroupHeads,
            },
            ..positions.clone()
        };
        for problem in [positions, group_heads] {
            assert_eq!(
                AttentionRace::from_problem(&problem),
                AttentionRace::OneQuery
            );
            let key = AttentionKey::at_depth(&problem, scoring(), false, 256);
            assert_eq!(AttentionRace::from_key(&key), AttentionRace::OneQuery);
        }
    }
}
