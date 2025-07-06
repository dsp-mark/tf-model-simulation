package com.example;

import java.util.Arrays;
import java.util.LinkedList;
import java.util.List;

public class WindowBuilder {
    private final List<float[]> window;
    private final int featureCount;

    public WindowBuilder(int windowSize, int featureCount) {
        this.featureCount = featureCount;
        this.window = new LinkedList<>();

        float[] seedRow = new float[] {
            37.661430f,  // CPU_Avg_Temp
            2.819725f,   // CPU_Avg_Util
            66.576022f,  // gpu_util_avg
            43.973167f,  // gpu_power_avg_w
            3.444581f,   // gpu_gram_avg_gib
            54.790160f   // gpu_temp
        };
        
        /*
         * Seed initial rows with data as if the server was off
         */
        for (int i = 0; i < windowSize; i++){
            float[] windowRow = Arrays.copyOf(seedRow, featureCount);
            this.window.add(windowRow);
        }
    }

    /*
     * Replaces the temperature of the input with the model's predicted
     * value
     */
    public void push(float[] benchmarkRow, float predictedGpuTemp){
        float[] newRow = Arrays.copyOf(benchmarkRow, featureCount);
        // Since the GPU temp is the last column, we replace that value
        newRow[featureCount-1] = predictedGpuTemp;

        this.window.remove(0);
        this.window.add(newRow);
    }

    /*
     * Getter function; Returns current input window shape (1,5,6) with 5 being the number
     * of windows and 6 being thenumber of features
     */
    public float[][][] getWindow() {
        float[][][] result = new float[1][this.window.size()][featureCount];
        for (int i = 0; i < this.window.size(); i++) {
            result[0][i] = this.window.get(i);
        }
        return result;
    }
}
