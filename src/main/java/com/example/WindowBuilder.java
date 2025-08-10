package com.example;

import java.util.Arrays;
import java.util.LinkedList;
import java.util.List;

public class WindowBuilder {
    private final List<float[]> window;
    private final int featureCount;
    private final boolean includeTargetInput;

    public WindowBuilder(int windowSize, int featureCount, boolean includeTargetInInput) {
        this.featureCount = featureCount;
        this.window = new LinkedList<>();
        this.includeTargetInput = includeTargetInInput;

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

        if (includeTargetInput) {
            newRow[featureCount-1] = predictedGpuTemp;
        }

        this.window.remove(0);
        this.window.add(newRow);
    }

    /*
     * Getter function; Returns current input
     */
    public float[][][] getWindow() {
        float[][][] result = new float[1][this.window.size()][featureCount];
        for (int i = 0; i < this.window.size(); i++) {
            result[0][i] = this.window.get(i);
        }
        return result;
    }
}
