package com.example;

import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

import ai.onnxruntime.OrtEnvironment;

public class App {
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
        PredictorEngine cnnBiDiLSTM = new PredictorEngine("cnn", Path.of("models/cnn_bidilstm.onnx"), env);
        PredictorEngine transformer = new PredictorEngine("transformer", Path.of("models/transformer.onnx"), env);

        List<String> modelNames = List.of(
            "cnnBiDiLSTM", 
            "transformer",
            "cnnBiDiLSTM_eval",
            "transformer_eval");
        PredictionLogger logger = new PredictionLogger(Paths.get("predictions.csv"), modelNames);
        WindowBuilder windowCnnBiDiLSTM = new WindowBuilder(5, 6);
        WindowBuilder windowTransformer = new WindowBuilder(5, 6);
        WindowBuilder windowCnnBiDiLSTM_eval = new WindowBuilder(5,6);
        WindowBuilder windowTransformer_eval = new WindowBuilder(5,6);

        /*
         * Inference
         */
        // We're pretending the servers were off, so the gpu_temperature inits at mean value
        float lastPredictionCnnBiDiLSTM = 54.790160f;
        float lastPredictionTransformer = 54.790160f;

        for (int step = 0; step < benchmarkData.size(); step++) {
            float[] row = benchmarkData.get(step);

            // Autoregressive - Receive their own predictions
            windowCnnBiDiLSTM.push(row, lastPredictionCnnBiDiLSTM);
            windowTransformer.push(row, lastPredictionTransformer);

            // Evaluation - Receive ground truth to ensure model is working as expected
            windowCnnBiDiLSTM_eval.push(row, row[5]);
            windowTransformer_eval.push(row, row[5]);


            float[][][] inputCnnBiDiLSTM = windowCnnBiDiLSTM.getWindow();
            float[][][] inputTransformer = windowTransformer.getWindow();
            float[][][] inputCnnBiDiLSTM_eval = windowCnnBiDiLSTM_eval.getWindow();
            float[][][] inputTransformer_eval = windowTransformer_eval.getWindow();

            float cnnBiDiLSTMPred = cnnBiDiLSTM.predict(inputCnnBiDiLSTM);
            float transformerPred = transformer.predict(inputTransformer);
            float cnnBiDiLSTMPred_eval = cnnBiDiLSTM.predict(inputCnnBiDiLSTM_eval);
            float transformerPred_eval = transformer.predict(inputTransformer_eval);

            lastPredictionCnnBiDiLSTM = cnnBiDiLSTMPred;
            lastPredictionTransformer = transformerPred;

            Map<String, Float> preds = Map.of(
                "cnnBiDiLSTM", cnnBiDiLSTMPred, 
                "transformer", transformerPred,
                "cnnBiDiLSTM_eval", cnnBiDiLSTMPred_eval,
                "transformer_eval", transformerPred_eval);
            logger.log(step, row[5], preds);
        }

        logger.close();
        cnnBiDiLSTM.close();
        transformer.close();
        env.close();
    }
}