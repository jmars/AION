# THE DRIVEN DMN — APPROVED DESIGN (ruled in session, 2026-11-20)

Status: APPROVED by the human in session: the §8 defaults stand (X = 8, the
low-arousal cadence floor ~1 emission per 8 ticks), and UNPROMPTED SPEECH IS
ALLOWED — the human's own examples: asking questions, and seeing if the human
is there (an epistemic question about the world — curiosity operating on its
own uncertainty, no crossing required). Covers todos #32 + #33 (one shape), under the
rulings #1099 (I/O are surfaces), #1122 (curiosity is the goal), #1124
(subject-thinking + response-worthiness), #1125 (scheduled emission dies),
#1126 (quiet = low cadence over the most recent X subjects).

## 0. The one-line shape

Emission stops being scheduled and becomes DRIVEN: a WORKING SET of recent
subjects (what crossed, what was retrieved, what was said) is held at low
arousal and thought about at low cadence; curiosity (expected epistemic gain)
scores the pool and decides both WHETHER to emit and WHAT about; a
response-worthiness judgment (was I addressed?) can promote a response to a
commit; the executor's actions stay whitelisted and results become material
(the loop reads what it fetched). Silence is lawful; quiet is never mute.

## 1. The subject working set (the mechanism the human guessed)

THE X RECENT SUBJECTS, held as a set of {source, text, epoch} entries:

- SOURCES (all existing, all lawful): a CROSSED event's text (the subject of
  what was said — #1124 step 1); the feed's retrieved material per tick (what
  memory offered); the loop's own last emission (the stream's tail — the
  stream-of-thought source); a promoted rule's goal (what sleep made
  permanent). NO new channel, NO new envelope kind: subjects are DATA on the
  world's own state, built where the tick already builds its context.
- SIZE: X = the drain-gate's own numbers give the shape (the working set is
  bounded by design — P33/P34). Proposal: X = 8, measured against the store's
  plateau (36 slots) and the feed's k (4) — tuned ONCE in the unit, quoted,
  never iterated.
- RECENCY: entries age out FIFO — the "most recent X" — with the ODE's arousal
  scaling how deep new entries push. Low arousal: new subjects displace
  slowly (old ones are kept warm); high arousal: fast. Arousal couples to the
  RATE of the working set's churn, never to the SELECTION inside it (P23).

## 2. The emission decision (curiosity, per #1122)

EACH TICK (at the cadence the arousal sets — see §4):

- CANDIDATE POOL = the working set's subjects, each rendered as a QUESTION
  CANDIDATE through the same template bank (the templates are content
  already shipped; the SUBJECTS become driven). Each candidate carries an
  expected epistemic gain: novelty (the Jev's own novelty output — already a
  first-class signal), the Judge's uncertainty on it (the calibration that
  exists), and the F-trend of asking it (the loop's own meter).
- SCORE = epistemic gain per unit load (curiosity is BOUNDED — the ODE owns
  admission; an insatiable asker is a load spike and the guard kills it).
  P23: cosine-only association; the score NEVER rewrites the store's ranking.
- EMIT OR NOT: a threshold on the score (the fixture's 1-per-tick becomes
  the FLOOR at full arousal — quiet means ~X^{-1} of the pool emits, at
  low cadence). ZERO emissions on a tick is lawful (silence).

## 3. Response-worthiness (#1124 step 2) — the CEN-side judgment

A CROSSED event whose subject is IN the working set asks: WAS I ADDRESSED?
The judgment is CEN-side (goal-forming, where discrete choice lives), scored
by the same Judge machinery (an addressed question is a request; the
calibrated novelty/relevance outputs already exist as features). It composes
with curiosity: a response is a COMMIT (an invariant move / an emit) that
outranks the pool's ordinary epistemic scoring when warranted — never
automatic, never a gate. The law: response is an ACT TYPE chosen for
reasons, scored with everything else.

## 4. The cadence coupling (quiet = low cadence, #1126)

- Arousal (4ce3c64) sets the emission FLOOR and the working-set churn rate.
- LOW arousal: the loop thinks about its X subjects at LOW cadence — one
  emission every ~X ticks, shallow loads, the stream visibly SLOWED but
  FLOWING (never silent — #1126's whole point).
- HIGH arousal: cadence to the floor (the fixture's 1/tick), working set
  churns fast.
- Sleep/dream unchanged: the day's material is what replays.

## 5. Actuation composes under this (#33)

- emit-becomes-real: the CEN may emit a Cmd when a candidate COMMITS (a
  response, a read). The whitelist (read-file / http-get / prolog-query) IS
  the curiosity action set. Results land in the workspace AND JOIN THE
  WORKING SET AS MATERIAL — the loop reads what it fetched; the epistemic
  loop closes.
- The executor's journal/laws unchanged.

## 6. What the fixture preserves (the honest CPU tier)

- SeededDmn survives RENAMED (FixtureDmnWorkload or similar) as the CPU
  deterministic WORKLOAD — the gates re-run byte-identically on it; it is
  measurement infrastructure (#1125), documented as such, never the default.
- The DRIVEN path needs deterministic scoring to be gate-testable offline:
  the curiosity score, the response judgment, the cadence coupling all get
  CPU-tier deterministic implementations (the Judge's real outputs already
  are; the novelty already is). The gate drives a scripted crossing and
  asserts: the subject entered the working set, the emission was ABOUT it,
  quiet emitted at low cadence (not zero), a response was judged and made,
  silence was lawful on a scripted empty stretch.
- NO wall clocks anywhere (cadence = tick counts).

## 7. Protocol consequences (stated, not hidden)

The DMN's emission distribution CHANGES BY DESIGN. Run 5's protocol must
pre-register it (fresh bands from fresh priors — M6's recurring questions,
M1's self-cost, the drain's envelope counts all move). Nothing retroactive;
runs 1-4 stand as what they measured.

## 8. Ruled (in session, 2026-11-20)

- X (the working-set size) = 8 (proposed against the store plateau, RULED).
- The cadence floor at low arousal = ~1 emission per 8 ticks (RULED).
- Response-worthiness MAY fire without a crossing — UNPROMPTED SPEECH IS
  ALLOWED: asking questions, seeing if the human is there (the human's
  examples, RULED).
- Nothing in §2-§5 reshaped.
## 9. THE ACCEPTANCE EXAMPLE (the human's own words, ruled in session 2026-11-20)

> me saying 'hello?' -> someone is talking to me -> who is that? (curiosity)
> -> respond -> epistemic goal drives the conversation (curiosity about
> this person, what they want, etc)

What the example SPECIFIES, each step a claim:

1. HEARING: the crossed line enters the working set (§1) — its subject is
   held, thought about at the current cadence.
2. ADDRESSEDNESS IS A BELIEF, NOT A BOOLEAN: "someone is talking to me" is
   the minimal theory of the event — an AGENT out there, addressing me.
   The response-worthiness judgment (§3) carries this content: its subject
   is not "hello" the string but A SPEAKER, unknown, wanting something.
3. "WHO IS THAT?" IS CURIOSITY WORKING ON THE SOURCE: total uncertainty
   about a maximally relevant entity (the interlocutor) scores highest —
   novelty maxed, no store answer exists. The machinery already scores
   this shape (the Jev's novelty, the Judge's uncertainty).
4. THE RESPONSE IS AN EPISTEMIC ACT: asking IS the response ("who are
   you?") — responding and asking are one act class; the conversation is
   curiosity's instrument.
5. THE CONVERSATION IS DRIVEN: successive ticks hold the PERSON as the
   working set's warm center; what-they-want, who-they-are are follow-up
   subjects; each reply crosses and re-enters. Sustained by §2's scoring,
   never by a script.

THE GATE CLAIM THIS MAKES: a scripted 'hello?' crossing produces a session
where the working set gains the speaker as a subject, the emission is
addressed (a who/what question or a reply), and follow-ups continue on the
driven path — asserted at CPU grain, deterministic, the fixture untouched.
