package com.example;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVPrinter;

public class PerformanceLogger implements AutoCloseable {
    private final CSVPrinter printer;

    public PerformanceLogger(Path outputPath) throws IOException {
        BufferedWriter writer = Files.newBufferedWriter(outputPath);
        printer = new CSVPrinter(writer, CSVFormat.DEFAULT.withHeader("step","model_name", "inference_time_microsec", "estimated_power_watt"));
    }

    public void log(int step, String modelName, long inferenceTimeMicros, float estimatedPower) throws IOException {
        printer.printRecord(step, modelName, inferenceTimeMicros, estimatedPower);
    }
    
    @Override
    public void close() throws Exception {
        printer.flush();
        printer.close();
    }
}


