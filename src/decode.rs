use crate::{Edit, Error, Objective, Plan, Weight, Workspace};

/// One transition followed by destination emissions. Edits expire after this frame.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a, T> {
    /// One weight per destination. A missing emission blocks arrival.
    pub emissions: &'a [T],
    /// Local replacements for the transition preceding the emissions.
    pub edits: &'a [Edit<T>],
}
impl<'a, T> Frame<'a, T> {
    /// Frame with no edge changes.
    pub fn new(emissions: &'a [T]) -> Self {
        Self {
            emissions,
            edits: &[],
        }
    }
}

/// An optimal path and all final scores. Infeasibility returns an empty path.
#[derive(Clone, Debug, PartialEq)]
pub struct Decoded<T> {
    /// Final score, or `None` for an unreachable endpoint.
    pub score: Option<T>,
    /// Initial state followed by one state per frame.
    pub path: Vec<usize>,
    /// Final scores even when the requested endpoint is unreachable.
    pub scores: Vec<T>,
}

/// Online Viterbi decoder. Stores four bytes per state per completed frame
/// for backtracking, plus linear working space. Failed frames are atomic.
#[derive(Debug)]
pub struct Stream<'a, T> {
    plan: &'a Plan<T>,
    current: Vec<T>,
    history: Vec<u32>,
    scratch: Workspace<T>,
}
impl<T: Weight> Plan<T> {
    fn start(&self, initial: &[T]) -> Result<(), Error> {
        if self.m != self.n || initial.len() != self.m {
            return Err(Error::Shape);
        }
        for &v in initial {
            self.objective.normalize(v)?;
        }
        Ok(())
    }
    /// Initialize a stream on a square plan. Initial scores precede frame zero.
    pub fn stream(&self, initial: &[T]) -> Result<Stream<'_, T>, Error> {
        self.start(initial)?;
        Ok(Stream {
            plan: self,
            current: initial.to_vec(),
            history: vec![],
            scratch: Workspace::default(),
        })
    }
    /// Decode an iterator of emission rows. Set `end` to constrain the final state.
    ///
    /// ```
    /// use tropical_kit::{INF, Matrix, Objective, Plan};
    /// let p = Plan::new(Matrix::try_from([[0, 5], [3, 0]])?, Objective::Min)?;
    /// let best = p.decode(&[0, INF], [[8, 1], [8, 1], [1, 7]], None)?;
    /// assert_eq!(best.path, [0, 1, 1, 0]);
    /// assert_eq!(best.score, Some(11));
    /// # Ok::<(), tropical_kit::Error>(())
    /// ```
    pub fn decode<R: AsRef<[T]>>(
        &self,
        initial: &[T],
        emissions: impl IntoIterator<Item = R>,
        end: Option<usize>,
    ) -> Result<Decoded<T>, Error> {
        self.check_end(end)?;
        let mut stream = self.stream(initial)?;
        let emissions = emissions.into_iter();
        stream.reserve_history(emissions.size_hint().0);
        for row in emissions {
            stream.advance(Frame::new(row.as_ref()))?;
        }
        Ok(stream.finish(end))
    }
    /// Decode an iterator of frames with optional temporary edits.
    pub fn decode_frames<'a>(
        &self,
        initial: &[T],
        frames: impl IntoIterator<Item = Frame<'a, T>>,
        end: Option<usize>,
    ) -> Result<Decoded<T>, Error> {
        self.check_end(end)?;
        let mut stream = self.stream(initial)?;
        let frames = frames.into_iter();
        stream.reserve_history(frames.size_hint().0);
        for frame in frames {
            stream.advance(frame)?;
        }
        Ok(stream.finish(end))
    }
    /// Compute final scores using linear storage, without retaining a path.
    pub fn forward<'a>(
        &self,
        initial: &[T],
        frames: impl IntoIterator<Item = Frame<'a, T>>,
    ) -> Result<Vec<T>, Error> {
        self.start(initial)?;
        let mut scores = initial.to_vec();
        let mut scratch = Workspace::default();
        for frame in frames {
            self.update(&mut scores, frame, &mut scratch)?;
        }
        Ok(scores)
    }
    /// Exact traceback by checkpoint and replay. For L frames and block length
    /// K, uses O(n(K + L/K) + L) extra storage and at most two passes. Choose
    /// K near the square root of L to balance checkpoint and trace storage.
    pub fn decode_checkpointed(
        &self,
        initial: &[T],
        frames: &[Frame<'_, T>],
        block: usize,
        end: Option<usize>,
    ) -> Result<Decoded<T>, Error> {
        if block == 0 {
            return Err(Error::Empty);
        }
        self.start(initial)?;
        self.check_end(end)?;
        let mut scores = initial.to_vec();
        let mut scratch = Workspace::default();
        let mut checkpoints = Vec::new();
        for chunk in frames.chunks(block) {
            checkpoints.push(scores.clone());
            for &frame in chunk {
                self.update(&mut scores, frame, &mut scratch)?
            }
        }
        let Some(mut j) = self.endpoint(&scores, end) else {
            return Ok(Decoded {
                score: None,
                path: vec![],
                scores,
            });
        };
        let score = Some(scores[j]);
        let mut path = Vec::with_capacity(frames.len() + 1);
        path.push(j);
        let mut trace = Vec::new();
        for (mut state, chunk) in checkpoints.into_iter().zip(frames.chunks(block)).rev() {
            trace.clear();
            for &frame in chunk {
                self.update(&mut state, frame, &mut scratch)?;
                trace.extend_from_slice(&scratch.out.witnesses);
            }
            for parents in trace.rchunks_exact(self.n) {
                j = parents[j] as usize;
                path.push(j);
            }
        }
        path.reverse();
        Ok(Decoded {
            score,
            path,
            scores,
        })
    }
    fn check_end(&self, end: Option<usize>) -> Result<(), Error> {
        if end.is_some_and(|j| j >= self.n) {
            Err(Error::Index)
        } else {
            Ok(())
        }
    }
    fn endpoint(&self, scores: &[T], end: Option<usize>) -> Option<usize> {
        let j = end.unwrap_or_else(|| {
            let mut best = 0;
            for j in 1..scores.len() {
                if match self.objective {
                    Objective::Min => scores[j] < scores[best],
                    Objective::Max => scores[j] > scores[best],
                } {
                    best = j
                }
            }
            best
        });
        (scores[j] != self.unreachable()).then_some(j)
    }
    fn update(
        &self,
        scores: &mut Vec<T>,
        frame: Frame<'_, T>,
        scratch: &mut Workspace<T>,
    ) -> Result<(), Error> {
        if frame.emissions.len() != self.n {
            return Err(Error::Shape);
        }
        // The initial state was checked by start(), and every subsequent
        // state by the emission pass. A successful narrow-range test also
        // proves the transition sums fit, including all losing paths.
        let short = if frame.edits.is_empty() && self.n <= 32 && self.method == crate::Method::Dense
        {
            if let crate::plan::Table::Packed {
                b,
                finite: true,
                range,
                ..
            } = &self.table
            {
                scratch.out.values.resize(self.n, T::MISSING);
                scratch.out.witnesses.resize(self.n, crate::NO_SOURCE);
                crate::small::reduce(
                    b,
                    scores,
                    self.objective,
                    *range,
                    &mut scratch.out.values,
                    &mut scratch.out.witnesses,
                )
            } else {
                false
            }
        } else {
            false
        };
        if !short {
            self.step_into(scores, frame.edits, scratch)?;
        }
        for (v, &cost) in scratch.out.values.iter_mut().zip(frame.emissions) {
            self.objective.normalize(cost)?;
            *v = if *v == self.unreachable() || cost == self.unreachable() {
                self.unreachable()
            } else {
                v.sum(cost).ok_or(Error::Overflow)?
            };
        }
        std::mem::swap(scores, &mut scratch.out.values);
        Ok(())
    }
}
impl<T: Weight> Stream<'_, T> {
    /// Current state scores in the original objective.
    pub fn scores(&self) -> &[T] {
        &self.current
    }
    /// Number of successful transitions.
    pub fn steps(&self) -> usize {
        self.history.len() / self.plan.n
    }
    /// Advance one frame. On error, scores and traceback history are unchanged.
    pub fn advance(&mut self, frame: Frame<'_, T>) -> Result<&[T], Error> {
        self.plan
            .update(&mut self.current, frame, &mut self.scratch)?;
        self.history.extend_from_slice(&self.scratch.out.witnesses);
        Ok(&self.current)
    }
    fn reserve_history(&mut self, count: usize) {
        // Limit speculative reservation for untrusted iterator hints.
        self.history
            .reserve(count.saturating_mul(self.plan.n).min(262_144));
    }
    fn finish(self, end: Option<usize>) -> Decoded<T> {
        let (score, path) = self.trace(end);
        Decoded {
            score,
            path,
            scores: self.current,
        }
    }
    /// Trace the current best path, optionally constraining its endpoint.
    /// Calling this does not consume the stream.
    pub fn result(&self, end: Option<usize>) -> Result<Decoded<T>, Error> {
        self.plan.check_end(end)?;
        let (score, path) = self.trace(end);
        Ok(Decoded {
            score,
            path,
            scores: self.current.clone(),
        })
    }
    fn trace(&self, end: Option<usize>) -> (Option<T>, Vec<usize>) {
        let mut path = Vec::new();
        let winner = self.plan.endpoint(&self.current, end);
        if let Some(mut j) = winner {
            path.reserve(self.steps() + 1);
            path.push(j);
            for parents in self.history.rchunks_exact(self.plan.n) {
                j = parents[j] as usize;
                path.push(j);
            }
            path.reverse();
        }
        (winner.map(|j| self.current[j]), path)
    }
}
