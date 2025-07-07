# TensorFlow Model Simulation

Testing how a CNN-BiDirectional LSTM model and a Transformer model compare when being fed their own predictions in inference mode.

Since the actual environment is CloudSimPlus in Java, the simulation is set up in Java as well.

Work done as part of CSUN REU Project 1 - Energy Efficiency.


## WindowBuilder

Used to take input data and transform it into the Windowed shapes that the TensorFlow models are expecting.

Class is initially set up to seed the initial windows to average values for each feature. (Likely will need to be changed.)

WindowBuilder can be used to assess (1) models when their predictions are fed in as past input, (2) models that receive ground truth.


## PredictorEngine

An abstract class that can be used to pull in any TensorFlow model (used for both the CNN-BiDirectional LSMT, and various transformer models in this simulation).


## PredictionLogger

Used to save model prediction in `predictions.csv`.