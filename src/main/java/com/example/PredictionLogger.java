package com.example;

import org.apache.commons.csv.*;

import java.io.*;
import java.nio.file.*;
import java.util.*;

public class PredictionLogger implements AutoCloseable {
    private final CSVPrinter csvPrinter;
    private final List<String> modelNames;

    public PredictionLogger(Path outputPath, List<String> modelNames) throws IOException {
        this.modelNames = modelNames;

        BufferedWriter writer = Files.newBufferedWriter(outputPath);
        List<String> headers = new ArrayList<>();
        headers.add("step");
        headers.add("ground_truth");
        headers.addAll(modelNames);

        this.csvPrinter = new CSVPrinter(writer, CSVFormat.DEFAULT.withHeader(headers.toArray(new String[0])));
    }

    public void log(int step, float groundTruth, Map<String, Float> predictions) throws IOException {
        List<Object> row = new ArrayList<>();
        row.add(step);
        row.add(groundTruth);

        for (String modelName : modelNames) {
            row.add(predictions.getOrDefault(modelName, Float.NaN));
        }
        csvPrinter.printRecord(row);
    }

    @Override
    public void close() throws Exception {
        csvPrinter.flush();
        csvPrinter.close();
    }
}
