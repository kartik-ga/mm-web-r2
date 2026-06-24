// Deployable actor inference via onnxruntime-web. Input: 660-d obs. Output: 12 raw actions.
import * as ort from "onnxruntime-web";

export class Policy {
  private constructor(private session: ort.InferenceSession, private inputName: string,
                      private outName: string, private dim: number) {}

  static async load(url: string, obsDim: number): Promise<Policy> {
    const session = await ort.InferenceSession.create(url, {
      executionProviders: ["wasm"], graphOptimizationLevel: "all",
    });
    return new Policy(session, session.inputNames[0], session.outputNames[0], obsDim);
  }

  async run(obs: Float32Array): Promise<Float32Array> {
    const t = new ort.Tensor("float32", obs, [1, this.dim]);
    const out = await this.session.run({ [this.inputName]: t });
    return out[this.outName].data as Float32Array; // (12,) raw isaac-order action
  }
}
