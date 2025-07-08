package com.example;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import ai.onnxruntime.OrtEnvironment;

public class ModelWrapper implements AutoCloseable {
    public final String name;
    public final PredictorEngine engine;
    public final WindowBuilder autoregressiveWindow;
    public final WindowBuilder evalWindow;

    private long lastInferenceTimeMicros = 0;
    private float lastPowerEstimate = 0;

    private final List<Float> autoregressiveSquaredErrors = new ArrayList<>();
    private final List<Float> evalSquaredErrors = new ArrayList<>();
    private final List<Long> autoregressiveInferenceTimes = new ArrayList<>();
    private final List<Long> evalInferenceTimes = new ArrayList<>();
    private final List<Float> autoregressivePowerDraws = new ArrayList<>();
    private final List<Float> evalPowerDraws = new ArrayList<>();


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

        autoregressiveSquaredErrors.add((float) Math.pow(prediction-input[5], 2));
        autoregressiveInferenceTimes.add(lastInferenceTimeMicros);
        autoregressivePowerDraws.add(lastPowerEstimate);

        return prediction;
    }

    public float predictEval(float[] input) throws Exception {
        float[][][] window = evalWindow.getWindow();

        long start = System.nanoTime();
        float prediction = engine.predict(window);
        long end = System.nanoTime();

        evalWindow.push(input, input[5]);

        long durationMicros = (end - start)/1000;
        float powerEstimate = estimatePower(name, durationMicros);

        evalSquaredErrors.add((float) Math.pow(prediction-input[5], 2));
        evalInferenceTimes.add(durationMicros);
        evalPowerDraws.add(powerEstimate);

        return prediction;
    }

    public long getLastInferenceTimeMicros() {
        return lastInferenceTimeMicros;
    }

    public float getLastPowerEstimate() {
        return lastPowerEstimate;
    }

    public double getAutoRmse() {
        return Math.sqrt(autoregressiveSquaredErrors.stream().mapToDouble(f -> f).average().orElse(0));
    }
    public double getEvalRmse() {
        return Math.sqrt(evalSquaredErrors.stream().mapToDouble(f -> f).average().orElse(0));
    }

    public long getMeanAutoTime() {
        return (long) autoregressiveInferenceTimes.stream().mapToLong(Long::longValue).average().orElse(0);
    }
    public long getMeanEvalTime() {
        return (long) evalInferenceTimes.stream().mapToLong(Long::longValue).average().orElse(0);
    }

    public long getMedianAutoTime() {
        return getMedian(autoregressiveInferenceTimes);
    }
    public long getMedianEvalTime() {
        return getMedian(evalInferenceTimes);
    }

    public long getMaxAutoTime() {
        return autoregressiveInferenceTimes.stream().mapToLong(Long::longValue).max().orElse(0);
    }

    public long getMaxEvalTime() {
        return evalInferenceTimes.stream().mapToLong(Long::longValue).max().orElse(0);
    }

    public float getMeanAutoPower() {
        return (float) autoregressivePowerDraws.stream().mapToDouble(Float::doubleValue).average().orElse(0);
    }
    public float getMeanEvalPower() {
        return (float) evalPowerDraws.stream().mapToDouble(Float::doubleValue).average().orElse(0);
    }

    public float getMedianAutoPower() {
        return getMedian(autoregressivePowerDraws);
    }
    public float getMedianEvalPower() {
        return getMedian(evalPowerDraws);
    }

    public double getMaxAutoPower() {
        return autoregressivePowerDraws.stream().mapToDouble(Float::doubleValue).max().orElse(0);
    }

    public double getMaxEvalPower() {
        return evalPowerDraws.stream().mapToDouble(Float::doubleValue).max().orElse(0);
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

    private <T extends Number> long getMedian(List<T> list) {
        return list.isEmpty() ? 0 : list.stream().mapToLong(Number::longValue).sorted()
            .skip(list.size() / 2).findFirst().orElse(0);
    }
}
