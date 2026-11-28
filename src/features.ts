/** V1 feature schema. Seed-compatible discrete ID encodings, not model training. */
export type Review = {
  review_id: number;
  card_id: number;
  note_id: number | null;
  deck_id: number | null;
  preset_id: number | null;
  day_offset: number;
  elapsed_days: number;
  elapsed_seconds: number;
  rating?: number;
  duration?: number;
  state?: number;
};
/** Answer fields are mandatory when committing an event. */
export type Answer = Review & {
  rating: 1 | 2 | 3 | 4;
  duration: number;
  state: 0 | 1 | 2 | 3;
};
const temper = (y: number) => {
  y ^= y >>> 11;
  y ^= (y << 7) & 0x9d2c5680;
  y ^= (y << 15) & 0xefc60000;
  y ^= y >>> 18;
  return y >>> 0;
};
export class MT19937 {
  words: Uint32Array;
  index: number;
  constructor(seed = 5489) {
    this.words = new Uint32Array(624);
    this.words[0] = seed >>> 0;
    for (let i = 1; i < 624; i++)
      this.words[i] =
        (Math.imul(
          1812433253,
          this.words[i - 1]! ^ (this.words[i - 1]! >>> 30),
        ) +
          i) >>>
        0;
    this.index = 624;
  }
  copy() {
    const other = Object.create(MT19937.prototype) as MT19937;
    other.words = this.words.slice();
    other.index = this.index;
    return other;
  }
  copyInto(other: MT19937) {
    other.words.set(this.words);
    other.index = this.index;
  }
  next() {
    if (this.index === 624) {
      for (let i = 0; i < 624; i++) {
        const y =
          ((this.words[i]! & 0x80000000) |
            (this.words[(i + 1) % 624]! & 0x7fffffff)) >>>
          0;
        this.words[i] =
          (this.words[(i + 397) % 624]! ^
            (y >>> 1) ^
            (y & 1 ? 0x9908b0df : 0)) >>>
          0;
      }
      this.index = 0;
    }
    return temper(this.words[this.index++]!);
  }
}
const TWO_PI_DAY = (Math.PI * 2) / 86400;
const PERIODS = [3, 7, 30, 100, 365, 3650, 36500] as const;
const PERIOD_FREQS = PERIODS.map((p) => (2 * Math.PI) / p);
const ENC_DIMS = [12, 12, 8, 8] as const;
const mod = (a: number, b: number) => ((a % b) + b) % b;
const elapsed = (n: number, mean: number, sd: number) =>
  ((n === -1 ? 0 : Math.log(1 + 1e-5 + n)) - mean) / sd;
const count = (n: number, mean: number, sd: number, base: number) =>
  (Math.log(base + n) - mean) / sd;
type CardHistory = {
  days: number;
  seconds: number;
  first: number;
  lastIndex: number;
  lastNew: number;
  firstTrig?: Float64Array;
};
const computeDayTrig = (day: number, out: Float64Array) => {
  for (let i = 0; i < 7; i++) {
    const angle = PERIOD_FREQS[i]! * mod(day, PERIODS[i]!);
    out[i * 2] = Math.sin(angle);
    out[i * 2 + 1] = Math.cos(angle);
  }
};
export class FeatureState {
  rng = new MT19937();
  encodings = Array.from({ length: 4 }, () => new Map<string, Float32Array>());
  cards = new Map<number, CardHistory>();
  first: number | undefined;
  previous = 0;
  today = -1;
  todayNew = 0;
  todayReviews = 0;
  index = 0;
  private scratchRng = new MT19937();
  private cachedDay = NaN;
  private cachedDayTrig = new Float64Array(14);
  ids(row: Review): string[] {
    return [
      String(row.card_id),
      row.note_id == null ? "missing-note:" + row.card_id : String(row.note_id),
      row.deck_id == null ? "missing-deck" : String(row.deck_id),
      row.preset_id == null ? "missing-preset" : String(row.preset_id),
    ];
  }
  makeInto(
    row: Review,
    query: boolean,
    features: Float32Array,
    base = 0,
    providedIds?: readonly string[],
  ): Float32Array {
    const day = this.first === undefined ? 0 : row.day_offset - this.first;
    const card = this.cards.get(row.card_id);
    const days = (card?.days ?? 0) + row.elapsed_days,
      seconds = (card?.seconds ?? 0) + row.elapsed_seconds;
    let todayNew = this.todayNew,
      todayReviews = this.todayReviews;
    if (day !== this.today) {
      todayNew = 0;
      todayReviews = -1;
    }
    todayReviews++;
    if (!card) todayNew++;
    const esAngle = mod(row.elapsed_seconds, 86400) * TWO_PI_DAY;
    const sAngle = mod(seconds, 86400) * TWO_PI_DAY;
    const rating = row.rating;
    features[base + 0] = elapsed(row.elapsed_days, 1.51, 1.62);
    features[base + 1] = elapsed(days, 2.14, 2.25);
    features[base + 2] = elapsed(row.elapsed_seconds, 9.96, 5.21);
    features[base + 3] = Math.sin(esAngle);
    features[base + 4] = Math.cos(esAngle);
    features[base + 5] = elapsed(seconds, 10.86, 5.8);
    features[base + 6] = Math.sin(sAngle);
    features[base + 7] = Math.cos(sAngle);
    features[base + 8] = query ? 0 : count(row.duration!, 8.9, 1.07, 10);
    features[base + 9] = !query && rating === 1 ? 1 : 0;
    features[base + 10] = !query && rating === 2 ? 1 : 0;
    features[base + 11] = !query && rating === 3 ? 1 : 0;
    features[base + 12] = !query && rating === 4 ? 1 : 0;
    features[base + 13] = row.note_id == null ? 1 : 0;
    features[base + 14] = row.deck_id == null ? 1 : 0;
    features[base + 15] = row.preset_id == null ? 1 : 0;
    features[base + 16] = Math.log(Math.log(Math.E + day - this.previous));
    features[base + 17] = (mod(day, 7) - 3) / 3;
    features[base + 18] = count(
      card ? Math.max(0, this.cards.size - card.lastNew) : 0,
      2.945,
      2.011,
      3,
    );
    features[base + 19] = count(
      card ? Math.max(0, this.index - card.lastIndex - 1) : 0,
      4.64,
      2.59,
      3,
    );
    features[base + 20] = count(todayNew, 2.55, 1.41, 3);
    features[base + 21] = count(todayReviews, 4.59, 1.3, 3);
    features[base + 22] = query ? 0 : row.state! - 2;
    features[base + 23] = query ? 1 : 0;

    const ids = providedIds ?? this.ids(row);
    let offset = base + 24;
    if (query) {
      const e0 = this.encodings[0]!.get(ids[0]!);
      const e1 = this.encodings[1]!.get(ids[1]!);
      const e2 = this.encodings[2]!.get(ids[2]!);
      const e3 = this.encodings[3]!.get(ids[3]!);
      if (e0 && e1 && e2 && e3) {
        features.set(e0, offset);
        features.set(e1, offset + 12);
        features.set(e2, offset + 24);
        features.set(e3, offset + 32);
        offset += 40;
      } else if (this.rng.index <= 584) {
        // Fast read-only peek: up to 40 MT19937 draws without twisting or copying words.
        const words = this.rng.words;
        let cursor = this.rng.index;
        const found = [e0, e1, e2, e3];
        for (let i = 0; i < 4; i++) {
          const enc = found[i];
          const dim = ENC_DIMS[i]!;
          if (enc) {
            features.set(enc, offset);
            offset += dim;
          } else {
            for (let j = 0; j < dim; j++)
              features[offset++] = (temper(words[cursor++]!) % 4) - 1.5;
          }
        }
      } else {
        this.rng.copyInto(this.scratchRng);
        const found = [e0, e1, e2, e3];
        for (let i = 0; i < 4; i++) {
          const enc = found[i];
          const dim = ENC_DIMS[i]!;
          if (enc) {
            features.set(enc, offset);
            offset += dim;
          } else {
            for (let j = 0; j < dim; j++)
              features[offset++] = (this.scratchRng.next() % 4) - 1.5;
          }
        }
      }
    } else {
      for (let i = 0; i < 4; i++) {
        let encoding = this.encodings[i]!.get(ids[i]!);
        const dim = ENC_DIMS[i]!;
        if (!encoding) {
          encoding = new Float32Array(dim);
          for (let j = 0; j < dim; j++)
            encoding[j] = (this.rng.next() % 4) - 1.5;
          this.encodings[i]!.set(ids[i]!, encoding);
        }
        features.set(encoding, offset);
        offset += dim;
      }
    }

    if (day !== this.cachedDay) {
      this.cachedDay = day;
      computeDayTrig(day, this.cachedDayTrig);
    }
    const dayTrig = this.cachedDayTrig;
    let firstTrig: Float64Array;
    if (card) {
      if (!card.firstTrig) {
        card.firstTrig = new Float64Array(14);
        computeDayTrig(card.first, card.firstTrig);
      }
      firstTrig = card.firstTrig;
    } else {
      firstTrig = dayTrig;
    }
    for (let i = 0; i < 7; i++) {
      features[offset++] = dayTrig[i * 2]!;
      features[offset++] = dayTrig[i * 2 + 1]!;
      features[offset++] = firstTrig[i * 2]!;
      features[offset++] = firstTrig[i * 2 + 1]!;
    }
    return features;
  }
  make(row: Review, query: boolean) {
    return this.makeInto(row, query, new Float32Array(92), 0);
  }
  record(row: Review) {
    const day = this.first === undefined ? 0 : row.day_offset - this.first;
    const old = this.cards.get(row.card_id);
    if (this.first === undefined) this.first = day;
    if (day !== this.today) {
      this.today = day;
      this.todayNew = 0;
      this.todayReviews = -1;
    }
    this.todayReviews++;
    if (!old) this.todayNew++;
    if (old) {
      old.days += row.elapsed_days;
      old.seconds += row.elapsed_seconds;
      old.lastIndex = this.index;
      old.lastNew = this.cards.size;
    } else {
      this.cards.set(row.card_id, {
        days: row.elapsed_days,
        seconds: row.elapsed_seconds,
        first: day,
        lastIndex: this.index,
        lastNew: this.cards.size + 1,
      });
    }
    this.previous = day;
    this.index++;
  }
}

export type FeatureSnapshot = {
  rng: number[];
  rngIndex: number;
  encodings: Array<Array<[string, number[]]>>;
  cards: Array<[number, Omit<CardHistory, "firstTrig">]>;
  first: number | null;
  previous: number;
  today: number;
  todayNew: number;
  todayReviews: number;
  index: number;
};
export function snapshotFeatures(state: FeatureState): FeatureSnapshot {
  return {
    rng: Array.from(state.rng.words),
    rngIndex: state.rng.index,
    encodings: state.encodings.map((m) =>
      [...m].map(([id, v]) => [id, Array.from(v)]),
    ),
    cards: [...state.cards].map(([id, v]) => [
      id,
      {
        days: v.days,
        seconds: v.seconds,
        first: v.first,
        lastIndex: v.lastIndex,
        lastNew: v.lastNew,
      },
    ]),
    first: state.first ?? null,
    previous: state.previous,
    today: state.today,
    todayNew: state.todayNew,
    todayReviews: state.todayReviews,
    index: state.index,
  };
}
export function restoreFeatures(snapshot: FeatureSnapshot): FeatureState {
  const finite = (v: unknown): v is number =>
    typeof v === "number" && Number.isFinite(v);
  if (
    !snapshot ||
    snapshot.rng.length !== 624 ||
    !snapshot.rng.every(
      (n) => Number.isInteger(n) && n >= 0 && n <= 0xffffffff,
    ) ||
    !Number.isInteger(snapshot.rngIndex) ||
    snapshot.rngIndex < 0 ||
    snapshot.rngIndex > 624 ||
    snapshot.encodings.length !== 4 ||
    !["previous", "today", "todayNew", "todayReviews", "index"].every((k) =>
      finite(snapshot[k as keyof FeatureSnapshot]),
    ) ||
    (snapshot.first !== null && !finite(snapshot.first))
  )
    throw Error("Invalid feature checkpoint");
  const state = new FeatureState();
  state.rng.words.set(snapshot.rng);
  state.rng.index = snapshot.rngIndex;
  state.encodings = snapshot.encodings.map((entries, i) => {
    const map = new Map<string, Float32Array>();
    for (const [id, values] of entries) {
      if (
        typeof id !== "string" ||
        id.length > 100 ||
        map.has(id) ||
        values.length !== [12, 12, 8, 8][i] ||
        !values.every((v) => [-1.5, -0.5, 0.5, 1.5].includes(v))
      )
        throw Error("Invalid identity checkpoint");
      map.set(id, Float32Array.from(values));
    }
    return map;
  });
  state.cards = new Map();
  for (const [id, value] of snapshot.cards) {
    if (
      !Number.isSafeInteger(id) ||
      state.cards.has(id) ||
      !["days", "seconds", "first", "lastIndex", "lastNew"].every((k) =>
        finite(value[k as keyof Omit<CardHistory, "firstTrig">]),
      )
    )
      throw Error("Invalid card checkpoint");
    state.cards.set(id, {
      days: value.days,
      seconds: value.seconds,
      first: value.first,
      lastIndex: value.lastIndex,
      lastNew: value.lastNew,
    });
  }
  state.first = snapshot.first ?? undefined;
  state.previous = snapshot.previous;
  state.today = snapshot.today;
  state.todayNew = snapshot.todayNew;
  state.todayReviews = snapshot.todayReviews;
  state.index = snapshot.index;
  if (
    !Number.isInteger(state.index) ||
    state.index < 0 ||
    state.cards.size > state.index
  )
    throw Error("Invalid feature counts");
  return state;
}
