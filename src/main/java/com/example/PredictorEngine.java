package com.example;

import java.nio.file.Path;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/*
 * NOTES:
 * - In python, we used tf2onnx to turn our TensorFlow models into Open Neural Network Exchange format (ONNX)
 * - The OrtEnvironment is the runtime for ONNX; it manages memory, threads, runtime state, and etc
 * - OrtSession is what's loading in the graph
 * - We need to give the input to the session using OnnxTensor
 * - We get results back from OrtSession.Result
 */


public class PredictorEngine implements AutoCloseable {
    private final OrtEnvironment env;
    private final OrtSession session;
    private final String inputName;
    private final String modelName;

    /*
     * Creates a new instance of a class of a TensorFlow model that
     * can be used by Java. Requires python to save the model as an ONNX file
     * and Java to import it using ONNX as well.
     * 
     * Takes in the environment created in App and adds the model to it so that all models are sharing the environment
     * 
     */

    public PredictorEngine(String modelName, Path modelPath, OrtEnvironment sharedEnv) throws OrtException {
        this.modelName = modelName;
        this.env = sharedEnv;
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        this.session = env.createSession(modelPath.toString(), options);
        this.inputName = session.getInputNames().iterator().next();
    }


    /**
     * Runs inference on either 2D (tabular) or 3D (windowed) input.
     * Automatically infers the correct tensor type based on input shape.
     */
    public float predict(Object input) throws OrtException {
        try (OnnxTensor inputTensor = createTensor(input);
             OrtSession.Result result = session.run(Map.of(inputName, inputTensor))) {

            Object rawOutput = result.get(0).getValue();

            if (rawOutput instanceof float[][] output2D) {
                return output2D[0][0];
            } else if (rawOutput instanceof float[] output1D) {
                return output1D[0];
            } else if (rawOutput instanceof Float scalar) {
                return scalar;
            } else {
                throw new IllegalArgumentException(
                    "Unexpected output shape from model '" + modelName + "': " + rawOutput.getClass()
                );
            }
        }
    }

    /**
     * Dynamically creates a tensor based on input rank.
     */
    private OnnxTensor createTensor(Object input) throws OrtException {
        if (input instanceof float[][]) {
            return OnnxTensor.createTensor(env, (float[][]) input);
        } else if (input instanceof float[][][]) {
            return OnnxTensor.createTensor(env, (float[][][]) input);
        } else {
            throw new IllegalArgumentException(
                "Unsupported input type for model '" + modelName + "': expected float[][] or float[][][]"
            );
        }
    }

    public String getModelName() {
        return modelName;
    }


    /*
     * Ensures that memory and threads are released by OrtSession and OrtEnvironment
     */
    @Override
    public void close() throws Exception {
        session.close();
    }
}
