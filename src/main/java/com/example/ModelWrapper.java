package com.example;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import ai.onnxruntime.OrtEnvironment;

public class ModelWrapper implements AutoCloseable {
    public final String name;
    public final PredictorEngine engine;
    private final boolean expects3D;
    private final WindowBuilder autoregressiveWindow;
    private final WindowBuilder evalWindow;

    private long lastInferenceTimeMicros = 0;
    private float lastPowerEstimate = 0;

    private final List<Float> autoregressiveSquaredErrors = new ArrayList<>();
    private final List<Float> evalSquaredErrors = new ArrayList<>();
    private final List<Long> autoregressiveInferenceTimes = new ArrayList<>();
    private final List<Long> evalInferenceTimes = new ArrayList<>();
    private final List<Float> autoregressivePowerDraws = new ArrayList<>();
    private final List<Float> evalPowerDraws = new ArrayList<>();


        public ModelWrapper(String name, Path modelPath, OrtEnvironment env,
                        int windowSize, int featureCount, boolean includeTargetInput) throws Exception {
        this.name = name;
        this.engine = new PredictorEngine(name, modelPath, env);
        this.expects3D = windowSize > 1 || includeTargetInput;
        this.autoregressiveWindow = expects3D ? new WindowBuilder(windowSize, featureCount, includeTargetInput) : null;
        this.evalWindow = expects3D ? new WindowBuilder(windowSize, featureCount, includeTargetInput) : null;
    }

public float predictAutoregressive(float[] input, float groundTruth) throws Exception {
    Object formattedInput = expects3D ? autoregressiveWindow.getWindow() : new float[][] { input };

    long start = System.nanoTime();
    float prediction = engine.predict(formattedInput);
    long end = System.nanoTime();

    if (expects3D) {
        autoregressiveWindow.push(input, prediction);
    }

    logStats(prediction, groundTruth, start, end, true);
    return prediction;
}

public float predictEval(float[] input, float groundTruth) throws Exception {
    long start = System.nanoTime();
    Object formattedInput = expects3D ? evalWindow.getWindow() : new float[][] { input };
    float prediction = engine.predict(formattedInput);
    long end = System.nanoTime();

    if (expects3D) evalWindow.push(input, groundTruth);
    logStats(prediction, groundTruth, start, end, false);
    return prediction;
}

    private void logStats(float prediction, float groundTruth, long start, long end, boolean isAuto) {
        long durationMicros = (end - start) / 1000;
        float power = estimatePower(name, durationMicros);

        lastInferenceTimeMicros = durationMicros;
        lastPowerEstimate = power;

        if (Float.isNaN(groundTruth)) return;

        if (isAuto) {
            autoregressiveSquaredErrors.add((float) Math.pow(prediction - groundTruth, 2));
            autoregressiveInferenceTimes.add(durationMicros);
            autoregressivePowerDraws.add(power);
        } else {
            evalSquaredErrors.add((float) Math.pow(prediction - groundTruth, 2));
            evalInferenceTimes.add(durationMicros);
            evalPowerDraws.add(power);
        }
    }


    public void logPerformance(int step, PerformanceLogger logger) throws Exception {
        logger.log(step, name, lastInferenceTimeMicros, lastPowerEstimate);
    }

    @Override
    public void close() throws Exception {
        engine.close();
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
