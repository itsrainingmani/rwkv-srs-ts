import { FeatureState, type Review, type Answer } from "./features.js";
import { type Weights, type ModelOptions, type NeuralBackend } from "./model.js";
export type { Review, Answer };
export declare class RWKV {
    features: FeatureState;
    readonly neural: NeuralBackend;
    private singleFeatures;
    constructor(weights: Weights, options?: ModelOptions);
    predict(row: Review): number;
    process(row: Answer): number;
    retain(row: Answer): void;
    retainMany(rows: readonly Answer[]): void;
    reset(): void;
    predictMany(rows: readonly Review[]): number[];
}
