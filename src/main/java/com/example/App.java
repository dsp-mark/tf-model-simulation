package com.example;

import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

import ai.onnxruntime.OrtEnvironment;

public class App {

    private static void printProgress(int current, int total) {
        int percent = (current * 100) / total;
        int bars = percent / 2;
        String bar = "[" + "=".repeat(bars) + " ".repeat(50 - bars) + "] ";
        System.out.print("\r" + bar + percent + "%");
    }


    public static void main(String[] args) throws Exception {
        List<float[]> benchmarkData = new ArrayList<>();

        /*
         * Reading in the benchmark data (testing subset; models haven't seen before)
         */

        try (Reader reader = Files.newBufferedReader(Paths.get("benchmark_input.csv"));
            CSVParser parser = new CSVParser(reader, CSVFormat.DEFAULT.withFirstRecordAsHeader())){
            for (CSVRecord record : parser) {
                float[] row = new float[6];
                for (int i = 0; i < 6; i++) {
                    row[i] = Float.parseFloat(record.get(i));
                }
                benchmarkData.add(row);
            }
        }

        /*
         * Settng up models, environment, windows, and logger
         */
        OrtEnvironment env = OrtEnvironment.getEnvironment();

        List<ModelWrapper> models = List.of(
            new ModelWrapper("cnnBiDiLSTM", Path.of("models/cnn_bidilstm.onnx"), env),
            new ModelWrapper("transformer", Path.of("models/transformer.onnx"), env),
            new ModelWrapper("schedSampTransformer", Path.of("models/sched_samp_transformer.onnx"), env),
            new ModelWrapper("schedSampInformer", Path.of("models/sched_samp_informer.onnx"), env),
            new ModelWrapper("schedSampPatchTST", Path.of("models/sched_samp_patchtst.onnx"), env),
            new ModelWrapper("schedSampPathformer", Path.of("models/sched_samp_pathformer.onnx"), env)
        );

        List<String> allModelNames = new ArrayList<>();
        for (ModelWrapper m : models) {
            allModelNames.add(m.name); 
            allModelNames.add(m.name + "_eval");
        }


        PredictionLogger predictionLogger = new PredictionLogger(Paths.get("predictions.csv"), allModelNames);
        PerformanceLogger performanceLogger = new PerformanceLogger(Paths.get("performance.csv"));

        /*
         * Inference
         */

        System.out.println("Evaluation starting!");
        System.out.println("This may take a moment since we are running several models.");

        for (int step = 0; step < benchmarkData.size(); step++){
            float[] row = benchmarkData.get(step);
            Map<String, Float> predictions = new LinkedHashMap<>();

            for (ModelWrapper m : models){
                float predAutoregressive = m.predictAutoregressive(row);
                float predEval = m.predictEval(row);
                predictions.put(m.name, predAutoregressive);
                predictions.put(m.name + "_eval", predEval);

                m.logPerformance(step, performanceLogger);
            }

            predictionLogger.log(step, row[5], predictions);

            printProgress(step, benchmarkData.size());
        }

        System.out.println("\nModel Benchmark Summary");
        System.out.printf("%-25s %-10s %-10s %-10s %-10s %-10s %-10s %-10s %-10s %-10s %-10s%n",
            "Model", "Auto RMSE",
            "Med μs", "Avg μs", "Max μs",
            "Med W", "Avg W", "Max W",
            "Eval Avg μs", "Eval Avg W", "Eval RMSE");

        for (ModelWrapper m : models) {
            System.out.printf("%-25s %-10.4f %-10d %-10d %-10d %-10.2f %-10.2f %-10.2f %-10d %-10.2f %-10.4f%n",
                m.name,
                m.getAutoRmse(),
                m.getMedianAutoTime(),
                m.getMeanAutoTime(),
                m.getMaxAutoTime(),
                m.getMedianAutoPower(),
                m.getMeanAutoPower(),
                m.getMaxAutoPower(),
                m.getMeanEvalTime(),
                m.getMeanEvalPower(),
                m.getEvalRmse()
            );
        }

        predictionLogger.close();
        performanceLogger.close();
        for (ModelWrapper m : models) {
            m.close();
        }
        env.close();
    }
}