package com.example;

import ai.onnxruntime.*;
import org.apache.commons.csv.*;

import java.io.*;
import java.nio.file.*;
import java.util.*;

public class App {
    public static void main(String[] args) throws IOException, OrtException {
        List<float[]> rawData = new ArrayList<>();
        String modelPath = Paths.get("models", "cnn_bidilstm.onnx").toAbsolutePath().toString();

        // CSV input loading
        try (Reader reader = Files.newBufferedReader(Paths.get("benchmark_input.csv"));
             CSVParser csvParser = new CSVParser(reader, CSVFormat.DEFAULT.withFirstRecordAsHeader())) {
            for (CSVRecord record : csvParser) {
                float[] row = new float[6];
                for (int i = 0; i < 6; i++) {
                    row[i] = Float.parseFloat(record.get(i));
                }
                rawData.add(row);
            }
        }

        // CSV output logging
        try (BufferedWriter writer = Files.newBufferedWriter(Paths.get("predictions.csv"));
             CSVPrinter csvPrinter = new CSVPrinter(writer, CSVFormat.DEFAULT.withHeader("step", "predicted_gpu_temp"))) {

            OrtEnvironment env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions options = new OrtSession.SessionOptions();
            OrtSession session = env.createSession(modelPath, options);

            List<float[]> window = new ArrayList<>();
            for (int i = 0; i < 5; i++) {
                float[] modifiedRow = Arrays.copyOf(rawData.get(i), 6);
                modifiedRow[5] = 0f;
                window.add(modifiedRow);
            }

            for (int step = 0; step <= rawData.size() - 6; step++) {
                // Create input of shape [1, 5, 6]
                float[][][] inputArray = new float[1][5][6];
                for (int t = 0; t < 5; t++) {
                    inputArray[0][t] = window.get(t);
                }

                OnnxTensor inputTensor = OnnxTensor.createTensor(env, inputArray);

                Map<String, OnnxTensor> inputs = Map.of("input", inputTensor);
                OrtSession.Result results = session.run(inputs);

                float[][] output = (float[][]) results.get(0).getValue();
                float predictedTemp = output[0][0];
                csvPrinter.printRecord(step, predictedTemp);

                float[] nextRow = Arrays.copyOf(rawData.get(step + 5), 6);
                nextRow[5] = predictedTemp;

                window.remove(0);
                window.add(nextRow);

                inputTensor.close();
                results.close();
            }

            session.close();
            env.close();
        }
    }
}