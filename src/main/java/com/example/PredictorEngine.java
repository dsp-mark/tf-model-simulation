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


    /*
     * Takes in the windowed input, provides it to the model, then gets the model's prediction
     */

    public float predict(float[][][] inputWindow) throws OrtException {
        try (OnnxTensor inputTensor = OnnxTensor.createTensor(env, inputWindow);
             OrtSession.Result result = session.run(Map.of(inputName, inputTensor))) {

            float[][] output = (float[][]) result.get(0).getValue();
            return output[0][0];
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
