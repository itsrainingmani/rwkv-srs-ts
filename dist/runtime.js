import { WASMModel } from "./wasm-model.js";
import { FeatureState } from "./features.js";
import { NeuralModel, } from "./model.js";
export class RWKV {
    features = new FeatureState();
    neural;
    singleFeatures = new Float32Array(92);
    constructor(weights, options = {}) {
        this.neural =
            options.neuralBackend ??
                (options.wasm
                    ? new WASMModel(options.wasm, weights, {
                        stateStorage: options.stateStorage,
                    })
                    : new NeuralModel(weights, options));
    }
    predict(row) {
        const ids = this.features.ids(row);
        return this.neural.run(this.features.makeInto(row, true, this.singleFeatures, 0, ids), ids);
    }
    process(row) {
        const ids = this.features.ids(row);
        const p = this.neural.run(this.features.makeInto(row, true, this.singleFeatures, 0, ids), ids, false);
        this.neural.run(this.features.makeInto(row, false, this.singleFeatures, 0, ids), ids, true);
        this.features.record(row);
        return p;
    }
    retain(row) {
        const ids = this.features.ids(row);
        this.neural.run(this.features.makeInto(row, false, this.singleFeatures, 0, ids), ids, true);
        this.features.record(row);
    }
    retainMany(rows) {
        const n = rows.length;
        if (n === 0)
            return;
        if (n === 1 || !this.neural.retainBatch) {
            for (let i = 0; i < n; i++)
                this.retain(rows[i]);
            return;
        }
        const idsList = new Array(n);
        for (let i = 0; i < n; i++)
            idsList[i] = this.features.ids(rows[i]);
        this.neural.checkCapacity?.(idsList);
        const features = new Float32Array(n * 92);
        for (let i = 0; i < n; i++) {
            this.features.makeInto(rows[i], false, features, i * 92, idsList[i]);
            this.features.record(rows[i]);
        }
        this.neural.retainBatch(features, idsList);
    }
    reset() {
        this.features = new FeatureState();
        this.neural.reset();
    }
    predictMany(rows) {
        const n = rows.length;
        if (n === 0)
            return [];
        if (n === 1 || !this.neural.predictBatch)
            return rows.map((row) => this.predict(row));
        const features = new Float32Array(n * 92);
        const idsList = new Array(n);
        for (let i = 0; i < n; i++) {
            const ids = this.features.ids(rows[i]);
            idsList[i] = ids;
            this.features.makeInto(rows[i], true, features, i * 92, ids);
        }
        return this.neural.predictBatch(features, idsList);
    }
}
//# sourceMappingURL=runtime.js.map