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
export declare class MT19937 {
    words: Uint32Array;
    index: number;
    constructor(seed?: number);
    copy(): MT19937;
    copyInto(other: MT19937): void;
    next(): number;
}
type CardHistory = {
    days: number;
    seconds: number;
    first: number;
    lastIndex: number;
    lastNew: number;
    firstTrig?: Float64Array;
};
export declare class FeatureState {
    rng: MT19937;
    encodings: Map<string, Float32Array<ArrayBufferLike>>[];
    cards: Map<number, CardHistory>;
    first: number | undefined;
    previous: number;
    today: number;
    todayNew: number;
    todayReviews: number;
    index: number;
    private scratchRng;
    private cachedDay;
    private cachedDayTrig;
    ids(row: Review): string[];
    makeInto(row: Review, query: boolean, features: Float32Array, base?: number, providedIds?: readonly string[]): Float32Array;
    make(row: Review, query: boolean): Float32Array<ArrayBufferLike>;
    record(row: Review): void;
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
export declare function snapshotFeatures(state: FeatureState): FeatureSnapshot;
export declare function restoreFeatures(snapshot: FeatureSnapshot): FeatureState;
export {};
