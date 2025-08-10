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
            // CNN-BiDiLSTM
            new ModelWrapper("cnnBiDiLSTM", Path.of("models/cnn-bidilstm.onnx"), env, 5, 6, true),
            new ModelWrapper("schedSampLinCnnBiDiLSTM", Path.of("models/sched_samp_lin_cnn-bidilstm.onnx"), env, 5, 6, true),
            new ModelWrapper("schedSampInvCnnBiDiLSTM", Path.of("models/sched_samp_inv_cnn-bidilstm.onnx"), env, 5, 6, true),

            // Transformer
            new ModelWrapper("transformer3", Path.of("models/transformer_3.onnx"), env, 3, 6, true),
            new ModelWrapper("transformer5", Path.of("models/transformer_5.onnx"), env, 5, 6, true),
            new ModelWrapper("transformer8", Path.of("models/transformer_8.onnx"), env, 8, 6, true),
            new ModelWrapper("nonAutoRegTransformer", Path.of("models/non_autoregressive_transformer.onnx"), env, 5, 2, false),
            new ModelWrapper("physicsTransformer", Path.of("models/physics_informed_transformer.onnx"), env, 5,6, true),
            new ModelWrapper("schedSampLinTransformer", Path.of("models/sched_samp_lin_transformer.onnx"), env, 5, 6, true),
            new ModelWrapper("schedSampInvTransformer", Path.of("models/sched_samp_inv_transformer.onnx"), env, 5, 6, true),
            new ModelWrapper("attnForcingTransformer", Path.of("models/attn_forcing_transformer.onnx"), env, 5, 6, true),

            // Informer
            new ModelWrapper("informer", Path.of("models/informer.onnx"), env, 8, 6, true),
            
            // PatchTST
            // new ModelWrapper("patchTST2", Path.of("models/patchTST_2.onnx"), env, 8, 6, true),
            // new ModelWrapper("patchTST4", Path.of("models/patchTST_4.onnx"), env, 8, 6, true),
            // new ModelWrapper("patchTST8", Path.of("models/patchTST_8.onnx"), env, 8, 6, true),

            // Pathformer
            // new ModelWrapper("pathformer", Path.of("models/pathformer.onnx"), env, 8, 6, true),
            new ModelWrapper("pathformer", Path.of("models/pathformer.onnx"), env, 8, 6, true),
            new ModelWrapper("nonAutoRegPathformer", Path.of("models/non_autoregressive_pathformer.onnx"), env, 8, 2, false),
            new ModelWrapper("attnForcingPathformer", Path.of("models/attn_forcing_pathformer.onnx"), env, 8, 6, true)
        );

        List<String> allModelNames = new ArrayList<>();
        for (ModelWrapper m : models) {
            allModelNames.add(m.name); 
            allModelNames.add(m.name + "_eval");
        }

        // XGBoost Models

        ModelWrapper xgbPowerModel = new ModelWrapper("xgb_power", Path.of("models/xgboost_power.onnx"), env, 1, 4, false);
        ModelWrapper xgbTempAutoModel = new ModelWrapper("xgb_temp_auto", Path.of("models/xgboost_temperature.onnx"), env, 1, 5, false);
        ModelWrapper xgbTempEvalModel = new ModelWrapper("xgb_temp_eval", Path.of("models/xgboost_temperature.onnx"), env, 1, 5, false);

        allModelNames.add("xgb_temp_auto");
        allModelNames.add("xgb_temp_eval");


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

            // for (ModelWrapper m : models){
            //     float predAutoregressive = m.predictAutoregressive(row);
            //     float predEval = m.predictEval(row);
            //     predictions.put(m.name, predAutoregressive);
            //     predictions.put(m.name + "_eval", predEval);

            //     m.logPerformance(step, performanceLogger);
            // }

            for (ModelWrapper m : models) {
                float predAutoregressive = m.predictAutoregressive(row, row[5]);
                float predEval = m.predictEval(row, row[5]);
                predictions.put(m.name, predAutoregressive);
                predictions.put(m.name + "_eval", predEval);
                m.logPerformance(step, performanceLogger);
            }



           float[] powerInput = new float[] {
                row[2], // gpu_util_avg
                row[4], // gpu_gram_avg_gib
                row[5], // gpu_gram_max_gib
                row[3]  // gpu_power_previous_avg_w
            };

            // No ground truth available for predicted power
            float predictedPower = xgbPowerModel.predictEval(powerInput, Float.NaN);

            // Temp prediction using predicted power
            float[] tempAutoInput = new float[] {
                row[0], row[1], row[2], predictedPower, row[4]
            };
            float tempAutoPred = xgbTempAutoModel.predictEval(tempAutoInput, row[5]);
            predictions.put("xgb_temp_auto", tempAutoPred);
            xgbTempAutoModel.logPerformance(step, performanceLogger);

            // // Temp prediction using actual power
            float[] tempEvalInput = new float[] {
                row[0], row[1], row[2], row[3], row[4]
            };
            float tempEvalPred = xgbTempEvalModel.predictEval(tempEvalInput, row[5]);
            predictions.put("xgb_temp_eval", tempEvalPred);
            xgbTempEvalModel.logPerformance(step, performanceLogger);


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

        System.out.printf("%-25s %-10.4f %-10d %-10d %-10d %-10.2f %-10.2f %-10.2f %-10d %-10.2f %-10.4f%n",
            xgbTempAutoModel.name,
            xgbTempAutoModel.getAutoRmse(),
            xgbTempAutoModel.getMedianAutoTime(),
            xgbTempAutoModel.getMeanAutoTime(),
            xgbTempAutoModel.getMaxAutoTime(),
            xgbTempAutoModel.getMedianAutoPower(),
            xgbTempAutoModel.getMeanAutoPower(),
            xgbTempAutoModel.getMaxAutoPower(),
            xgbTempAutoModel.getMeanEvalTime(),
            xgbTempAutoModel.getMeanEvalPower(),
            xgbTempAutoModel.getEvalRmse()
        );

        System.out.printf("%-25s %-10.4f %-10d %-10d %-10d %-10.2f %-10.2f %-10.2f %-10d %-10.2f %-10.4f%n",
            xgbTempEvalModel.name,
            xgbTempEvalModel.getAutoRmse(),
            xgbTempEvalModel.getMedianAutoTime(),
            xgbTempEvalModel.getMeanAutoTime(),
            xgbTempEvalModel.getMaxAutoTime(),
            xgbTempEvalModel.getMedianAutoPower(),
            xgbTempEvalModel.getMeanAutoPower(),
            xgbTempEvalModel.getMaxAutoPower(),
            xgbTempEvalModel.getMeanEvalTime(),
            xgbTempEvalModel.getMeanEvalPower(),
            xgbTempEvalModel.getEvalRmse()
        );



        predictionLogger.close();
        performanceLogger.close();
        for (ModelWrapper m : models) {
            m.close();
        }
        xgbPowerModel.close();
        xgbTempAutoModel.close();
        xgbTempEvalModel.close();
        env.close();
    }
}