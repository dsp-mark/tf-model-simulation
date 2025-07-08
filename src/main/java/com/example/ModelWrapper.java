package com.example;
import java.nio.file.Path;

import ai.onnxruntime.OrtEnvironment;

public class ModelWrapper implements AutoCloseable {
    public final String name;
    public final PredictorEngine engine;
    public final WindowBuilder autoregressiveWindow;
    public final WindowBuilder evalWindow;

    private long lastInferenceTimeMicros = 0;
    private float lastPowerEstimate = 0;

    public ModelWrapper(String name, Path modelPath, OrtEnvironment env) throws Exception {
        this.name = name;
        this.engine = new PredictorEngine(name, modelPath, env);
        this.autoregressiveWindow = new WindowBuilder(5,6);
        this.evalWindow = new  WindowBuilder(5,6);
    }

    public float predictAutoregressive(float[] input) throws Exception {
        float [][][] window = autoregressiveWindow.getWindow();

        long start = System.nanoTime();
        float prediction = engine.predict(window);
        long end = System.nanoTime();

        lastInferenceTimeMicros = (end - start) / 1000;
        lastPowerEstimate = estimatePower(name, lastInferenceTimeMicros);

        autoregressiveWindow.push(input, prediction);
        return prediction;
    }

    public float predictEval(float[] input) throws Exception {
        float[][][] window = evalWindow.getWindow();

        long start = System.nanoTime();
        float prediction = engine.predict(window);
        long end = System.nanoTime();

        evalWindow.push(input, input[5]);

        return prediction;
    }

    public long getLastInferenceTimeMicros() {
        return lastInferenceTimeMicros;
    }

    public float getLastPowerEstimate() {
        return lastPowerEstimate;
    }

    public void logPerformance(int step, PerformanceLogger logger) throws Exception {
        logger.log(step, name, lastInferenceTimeMicros, lastPowerEstimate);
    }

    @Override
    public void close() throws Exception{
        engine.close();
    }

    private float estimatePower(String modelName, long durationMicros) {
        float wattsPerMs = switch (modelName) {
            case "cnnBiDiLSTM" -> 0.35f;
            case "transformer" -> 0.50f;
            case "schedSampTransformer" -> 0.60f;
            case "schedSampInformer" -> 0.55f;
            case "schedSampPatchtst" -> 0.45f;
            case "schedSampPathformer" -> 0.58f;
            default -> 0.50f;
        };
        return (durationMicros / 1000f) * wattsPerMs;
    }

}
