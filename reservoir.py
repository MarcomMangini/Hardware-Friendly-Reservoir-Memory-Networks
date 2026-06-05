import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV 
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler


### previous reservoir models ###

### conventional Echo State Network (ESN)  with leaky integrator neurons ### 
        
class ReservoirCell(keras.layers.Layer):
#builds a reservoir as a hidden dynamical layer for a recurrent neural network

    def __init__(self, units, 
                 input_scaling = 1.0, bias_scaling = 1.0,
                 spectral_radius =0.99, 
                 leaky = 1, activation = tf.nn.tanh,
                 **kwargs):
        self.units = units 
        self.state_size = units
        self.input_scaling = input_scaling 
        self.bias_scaling = bias_scaling
        self.spectral_radius = spectral_radius
        self.leaky = leaky #leaking rate
        self.activation = activation
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
        #build the recurrent weight matrix
        #uses circular law to determine the values of the recurrent weight matrix
        #rif. paper 
        # Gallicchio, Claudio, Alessio Micheli, and Luca Pedrelli. 
        # "Fast spectral radius initialization for recurrent neural networks."
        # INNS Big Data and Deep Learning conference. Springer, Cham, 2019.
        value  = (self.spectral_radius / np.sqrt(self.units)) * (6/np.sqrt(12))
        W = tf.random.uniform(shape = (self.units, self.units), minval = -value,maxval = value)
        self.recurrent_kernel = W   
        
        #build the input weight matrix
        self.kernel = tf.random.uniform(shape = (input_shape[-1], self.units), minval = -self.input_scaling, maxval = self.input_scaling)
                         
        #initialize the bias 
        self.bias = tf.random.uniform(shape = (self.units,), minval = -self.bias_scaling, maxval = self.bias_scaling)
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]

        input_part = tf.matmul(inputs, self.kernel)
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel)
        if self.activation!=None:
            output = prev_output * (1-self.leaky) + self.activation(input_part+ self.bias+ state_part) * self.leaky
        else:
            output = prev_output * (1-self.leaky) + (input_part+ self.bias+ state_part) * self.leaky
        
        return output, [output]

class ESN(keras.Model):
    #Implements an Echo State Network model for time-series classification problems
    #
    # The architecture comprises a recurrent layer with ReservoirCell,
    # followed by a trainable dense readout layer for classification
    
    def __init__(self, units,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,
                 leaky = 1, 
                 readout_regularizer = 1.0,
                 activation = tf.nn.tanh,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        self.reservoir = keras.Sequential([
            keras.layers.RNN(cell = ReservoirCell(units = units,
                                                    input_scaling = input_scaling,
                                                    bias_scaling = bias_scaling,
                                                    spectral_radius = spectral_radius,
                                                    leaky = leaky, activation=activation))
        ])
        self.readout = RidgeClassifier(alpha = readout_regularizer, solver = 'svd')
        self.units = units
        
    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output
        
    def call(self, inputs):
        #create a numpy version of the input, which has an explicit first dimension given by num_samples
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output
    
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        x_train_states = self.reservoir(x)
        
        self.readout.fit(x_train_states, y)

        
    def evaluate(self, x, y):
        x_train_states = self.reservoir(x)
        return self.readout.score(x_train_states,y)
    

class ESN_readoutCV(keras.Model):
    #Implements an Echo State Network model for time-series classification problems
    #
    # The architecture comprises a recurrent layer with ReservoirCell,
    # followed by a trainable dense readout layer for classification
    # The readout layer is trained using a RidgeClassifierCV --- this means that the regularization parameter is selected via cross-validation automatically
    # on a grid of values specified by the user
    
    def __init__(self, units,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,
                 leaky = 1, 
                 activation = tf.nn.tanh,
                 features_dim = 1,
                 batch_size = None,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 # here, cv = None means that leaves one sample out cross-validation is used
                 # lambda_min and lambda_max define the range of regularization parameters to be considered (on a log scale)
                 **kwargs):
        
        super().__init__(**kwargs)
        
        self.reservoir = keras.Sequential([
            keras.layers.RNN(cell = ReservoirCell(units = units,
                                                    input_scaling = input_scaling,
                                                    bias_scaling = bias_scaling,
                                                    spectral_radius = spectral_radius,
                                                    leaky = leaky, activation=activation))
        ])
        self.readout = RidgeClassifierCV(alphas = np.logspace(lambda_min,lambda_max,num_lambdas), cv = cv)
        self.units = units
        self.features_dim = features_dim
        self.batch_size = batch_size

        
    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output
        
    def call(self, inputs):
        #create a numpy version of the input, which has an explicit first dimension given by num_samples
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output
    
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        x_train_states = self.reservoir(x)
        
        self.readout.fit(x_train_states, y)

        
    def evaluate(self, x, y):
        x_train_states = self.reservoir(x)
        return self.readout.score(x_train_states,y)
    
### ESN with ring-shaped recurrent connectivity ###
       
    
class RingReservoirCell(keras.layers.Layer):
#builds a ring reservoir as a hidden dynamical layer for a recurrent neural network
#differently from a conventional reservoir layer, in this case the units in the recurrent
#layer are organized to form a cycle (i.e., a ring)


    def __init__(self, units, 
                 input_scaling = 1.0, bias_scaling = 1.0,
                 spectral_radius =0.99, 
                 leaky = 1., activation = tf.nn.tanh,
                 **kwargs):
        self.units = units
        self.state_size = units
        self.input_scaling = input_scaling
        self.bias_scaling = bias_scaling
        self.spectral_radius = spectral_radius
        self.leaky = leaky
        self.activation = activation
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
              
        #build the recurrent weight matrix
        I = tf.linalg.eye(self.units)
        W = self.spectral_radius * tf.concat([I[:,-1:],I[:,0:-1]],axis = 1)
        self.recurrent_kernel = W        

        #build the input weight matrix
        self.kernel = tf.random.uniform(shape = (input_shape[-1], self.units), minval = -self.input_scaling, maxval = self.input_scaling)
        
        
        self.bias = tf.random.uniform(shape = (self.units,), minval = -self.bias_scaling, maxval = self.bias_scaling)
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]

        input_part = tf.matmul(inputs, self.kernel)
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel)
        if self.activation!=None:
            output = prev_output * (1-self.leaky) + self.activation(input_part+ self.bias+ state_part) * self.leaky
        else:
            output = prev_output * (1-self.leaky) + (input_part+ self.bias+ state_part) * self.leaky
        
        return output, [output]
   


class RingESN_readoutCV(keras.Model):
    #Implements an Echo State Network model for time-series classification problems
    #
    # The architecture comprises a recurrent layer with ReservoirCell,
    # followed by a trainable dense readout layer for classification
    # The readout layer is trained using a RidgeClassifierCV
    
    def __init__(self, units,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,
                 leaky = 1, 
                 activation = tf.nn.tanh,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        
        self.reservoir = keras.Sequential([
                keras.layers.RNN(cell = RingReservoirCell(units = units,
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky, activation=activation))
        ])
        self.readout = RidgeClassifierCV(alphas = np.logspace(lambda_min,lambda_max,num_lambdas), cv = cv)
        self.units = units


        
    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output
        
    def call(self, inputs):
        #create a numpy version of the input, which has an explicit first dimension given by num_samples
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output
    
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        x_train_states = self.reservoir(x)
       
        self.readout.fit(x_train_states, y)

        
    def evaluate(self, x, y):
        x_train_states = self.reservoir(x)
        return self.readout.score(x_train_states,y)
    
    


### Deep versions ###

class DeepESN_readoutCV(keras.Model):
    #Implements a Deep Echo State Network model for time-series classification problems
    #
    # The architecture comprises a pipeline of recurrent layers with ReservoirCell,
    # followed by a trainable dense readout layer for classification
    # The readout layer is trained using a RidgeClassifierCV
    
    def __init__(self, units,
                 num_layers = 3,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9, 
                 inter_scaling = 1.0,
                 leaky = 1, 
                 activation = tf.nn.tanh,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        #finds how many units are needed in each layer
        units_per_layer = int(units/num_layers)

        self.actual_units = units_per_layer * num_layers
        
        
        self.reservoir = keras.Sequential([
                    keras.layers.RNN(cell = ReservoirCell(units = units_per_layer,
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky, activation=activation),
                                    return_sequences = True, return_state = True)
        ])

        #adds the pipeline of reservoir layers into the architecture
        #notice that all the layers share the same value of the spectral radius and of the bias scaling
        #the first layer is featured by an input scaling, while the other layers have an inter_scaling
        for i in range(num_layers-2):
            self.reservoir.add(
                keras.layers.RNN(cell = ReservoirCell(units = units_per_layer,
                                                    input_scaling = inter_scaling,
                                                    bias_scaling = bias_scaling,
                                                    spectral_radius = spectral_radius,
                                                    leaky = leaky, activation=activation),
                                return_sequences = True, return_state = True)
            )
        self.reservoir.add(
            keras.layers.RNN(cell = ReservoirCell(units = units_per_layer,
                                                input_scaling = inter_scaling,
                                                bias_scaling = bias_scaling,
                                                spectral_radius = spectral_radius,   
                                                leaky = leaky, activation=activation),
                            return_sequences = False)
        )
        self.readout = RidgeClassifierCV(alphas = np.logspace(lambda_min,lambda_max,num_lambdas), cv = cv)
        self.units = units

        

    def call(self, inputs):
        x = inputs
        for i in range(len(self.reservoir.layers)-1):
            allstates,r = self.reservoir.layers[i](x)
            if (i==0):
                reservoir_states = r
            else:
                reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
            x = allstates
        r = self.reservoir.layers[-1](x)
        reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
        output = self.readout.predict(reservoir_states)
        return output
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        
        xr = x
        for i in range(len(self.reservoir.layers)-1):
            allstates,r = self.reservoir.layers[i](xr)
            if (i==0):
                x_train_states = r
            else:
                x_train_states = np.concatenate((x_train_states,r), axis = 1)
            xr = allstates
        r = self.reservoir.layers[-1](xr)
        x_train_states = np.concatenate((x_train_states,r), axis = 1)
        self.readout.fit(x_train_states, y)
    
    def evaluate(self, x, y):
        xr = x
        for i in range(len(self.reservoir.layers)-1):
            allstates,r = self.reservoir.layers[i](xr)
            if (i==0):
                x_train_states = r
            else:
                x_train_states = np.concatenate((x_train_states,r), axis = 1)
            xr = allstates
        r = self.reservoir.layers[-1](xr)
        x_train_states = np.concatenate((x_train_states,r), axis = 1)
        return self.readout.score(x_train_states,y)
    
    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        x = inputs
        for i in range(len(self.reservoir.layers)-1):
            allstates,r = self.reservoir.layers[i](x)
            if (i==0):
                reservoir_states = r
            else:
                reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
            x = allstates
        r = self.reservoir.layers[-1](x)
        reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
        output = self.readout.predict(reservoir_states)
        return output
    

class RingDeepESN_readoutCV(keras.Model):
    #Implements a Deep Echo State Network model for time-series classification problems
    #
    # The architecture comprises a pipeline of recurrent layers with ReservoirCell,
    # followed by a trainable dense readout layer for classification
    # The readout layer is trained using a RidgeClassifierCV
    
    def __init__(self, units,
                 num_layers = 3,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9, 
                 inter_scaling = 1.0,
                 leaky = 1, 
                 activation = tf.nn.tanh,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        #finds how many units are needed in each layer
        units_per_layer = int(units/num_layers)

        self.actual_units = units_per_layer * num_layers
        
        
        self.reservoir = keras.Sequential([
                    keras.layers.RNN(cell = RingReservoirCell(units = units_per_layer,
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky, activation=activation),
                                    return_sequences = True, return_state = True)
        ])

        #adds the pipeline of reservoir layers into the architecture
        #notice that all the layers share the same value of the spectral radius and of the bias scaling
        #the first layer is featured by an input scaling, while the other layers have an inter_scaling
        for i in range(num_layers-2):
            self.reservoir.add(
                keras.layers.RNN(cell = RingReservoirCell(units = units_per_layer,
                                                    input_scaling = inter_scaling,
                                                    bias_scaling = bias_scaling,
                                                    spectral_radius = spectral_radius,
                                                    leaky = leaky, activation=activation),
                                return_sequences = True, return_state = True)
            )
        self.reservoir.add(
            keras.layers.RNN(cell = RingReservoirCell(units = units_per_layer,
                                                input_scaling = inter_scaling,
                                                bias_scaling = bias_scaling,
                                                spectral_radius = spectral_radius,   
                                                leaky = leaky, activation=activation),
                            return_sequences = False)
        )
        self.readout = RidgeClassifierCV(alphas = np.logspace(lambda_min,lambda_max,num_lambdas), cv = cv)
        self.units = units

        

    def call(self, inputs):
        x = inputs
        for i in range(len(self.reservoir.layers)-1):
            allstates,r = self.reservoir.layers[i](x)
            if (i==0):
                reservoir_states = r
            else:
                reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
            x = allstates
        r = self.reservoir.layers[-1](x)
        reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
        output = self.readout.predict(reservoir_states)
        return output
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        
        xr = x
        for i in range(len(self.reservoir.layers)-1):
            allstates,r = self.reservoir.layers[i](xr)
            if (i==0):
                x_train_states = r
            else:
                x_train_states = np.concatenate((x_train_states,r), axis = 1)
            xr = allstates
        r = self.reservoir.layers[-1](xr)
        x_train_states = np.concatenate((x_train_states,r), axis = 1)
        self.readout.fit(x_train_states, y)
    
    def evaluate(self, x, y):
        xr = x
        for i in range(len(self.reservoir.layers)-1):
            allstates,r = self.reservoir.layers[i](xr)
            if (i==0):
                x_train_states = r
            else:
                x_train_states = np.concatenate((x_train_states,r), axis = 1)
            xr = allstates
        r = self.reservoir.layers[-1](xr)
        x_train_states = np.concatenate((x_train_states,r), axis = 1)
        return self.readout.score(x_train_states,y)
    
    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        x = inputs
        for i in range(len(self.reservoir.layers)-1):
            allstates,r = self.reservoir.layers[i](x)
            if (i==0):
                reservoir_states = r
            else:
                reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
            x = allstates
        r = self.reservoir.layers[-1](x)
        reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
        output = self.readout.predict(reservoir_states)
        return output
    



### Euler State Network (EuSN) with anti-symmetric recurrent weights ###

    
class EulerReservoirCell(keras.layers.Layer):
    #Implements the reservoir layer of the Euler State Network
    # - the state transition function is achieved by Euler discretization of an ODE
    # - the recurrent weight matrix is constrained to have an anti-symmetric (i.e., skew-symmetric) structure
    
    def __init__(self, units, 
                 input_scaling = 1., bias_scaling = 1.0, recurrent_scaling = 1,
                 epsilon = 0.01, gamma = 0.001, 
                 activation = tf.nn.tanh,
                 **kwargs):
        
        
        self.units = units
        self.state_size = units
        self.input_scaling = input_scaling
        self.recurrent_scaling = recurrent_scaling
        self.bias_scaling = bias_scaling
        
        self.epsilon = epsilon
        self.gamma = gamma

        self.activation = activation
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
        #build the recurrent weight matrix
        I = tf.linalg.eye(self.units)       
        W = tf.random.uniform(shape = (self.units, self.units), minval = -self.recurrent_scaling,maxval = self.recurrent_scaling)
        self.recurrent_kernel = (W - tf.transpose(W) - self.gamma* I)

        #build the input weight matrix
        self.kernel = tf.random.uniform(shape = (input_shape[-1], self.units), minval = -self.input_scaling, maxval = self.input_scaling)
              
        #bias vector
        self.bias = tf.random.uniform(shape = (self.units,), minval = -self.bias_scaling, maxval = self.bias_scaling)
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]

        input_part = tf.matmul(inputs, self.kernel)
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel)
        if self.activation!=None:
            output = prev_output + self.epsilon * self.activation(input_part+ self.bias+ state_part)
        else:
            output = prev_output + self.epsilon * (input_part+ self.bias+ state_part)
        
        return output, [output]

class EuSN(keras.Model):
    #Implements an Euler State Network model for time-series classification problems
    #
    # The architecture comprises a recurrent layer with EulerReservoirCell,
    # followed by a trainable dense readout layer for classification

    def __init__(self, units,
                 input_scaling = 1., bias_scaling = 1.0, recurrent_scaling = 1,
                 epsilon = 0.01, gamma = 0.001, 
                 readout_regularizer = 1.0,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        self.reservoir = keras.Sequential([
                keras.layers.RNN(cell = EulerReservoirCell(units = units,
                                                                input_scaling = input_scaling,
                                                                bias_scaling = bias_scaling,
                                                                recurrent_scaling = recurrent_scaling,
                                                                epsilon = epsilon,
                                                                gamma = gamma)),
        ])
        
        self.readout = RidgeClassifier(alpha = readout_regularizer, solver = 'svd')
        self.units = units
               
        
    def call(self, inputs):
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output

    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        x_train_states = self.reservoir(x)
       
        self.readout.fit(x_train_states, y)
        
    def evaluate(self, x, y):
        x_train_states = self.reservoir(x)
        return self.readout.score(x_train_states,y)
    
    
class EuSN_readoutCV(keras.Model):
    #Implements an Euler State Network model for time-series classification problems
    #
    # The architecture comprises a recurrent layer with EulerReservoirCell,
    # followed by a trainable dense readout layer for classification
    # The readout layer is trained using a RidgeClassifierCV

    def __init__(self, units,
                 input_scaling = 1., bias_scaling = 1.0, recurrent_scaling = 1,
                 epsilon = 0.01, gamma = 0.001, 
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        self.reservoir = keras.Sequential([
            keras.layers.RNN(cell = EulerReservoirCell(units = units,
                                                            input_scaling = input_scaling,
                                                            bias_scaling = bias_scaling,
                                                            recurrent_scaling = recurrent_scaling,
                                                            epsilon = epsilon,
                                                            gamma = gamma)),
        ])
        
        self.readout = RidgeClassifierCV(alphas = np.logspace(lambda_min,lambda_max,num_lambdas), cv = cv)
        self.units = units

       
        
    def call(self, inputs):
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output

    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        x_train_states = self.reservoir(x)
       
        self.readout.fit(x_train_states, y)
        
    def evaluate(self, x, y):
        x_train_states = self.reservoir(x)
        return self.readout.score(x_train_states,y)
    

### Residual Echo State Networks ###

class ResidualReservoirCell(keras.layers.Layer):
    #Implements the reservoir layer of the Residual Echo State Network
    #Notice that the possible values for the orthogonal connections are:
    # 'random': random orth matrix generated by the QR decomposition
    # 'identity': baseline with identity matrix
    # 'ring': variant with a ring-shaped connectivity in the orthogonal connections
        
    def __init__(self, units, 
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,
                 alpha = 0.5, beta = 0.5,
                 activation = tf.nn.tanh,
                 o_type = 'random', #type of orthogonal connections
                 **kwargs):
        
        
        self.units = units
        self.state_size = units
        self.input_scaling = input_scaling
        self.bias_scaling = bias_scaling
        self.spectral_radius = spectral_radius
        
        self.alpha = alpha # coefficient for the residual connections
        self.beta = beta # coefficient for the conventional reservoir component
        
        self.o_type = o_type

        self.activation = activation
        

        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
        #build the recurrent weight matrix
        #uses circular law to determine the values of the recurrent weight matrix
        #rif. paper 
        # Gallicchio, Claudio, Alessio Micheli, and Luca Pedrelli. 
        # "Fast spectral radius initialization for recurrent neural networks."
        # INNS Big Data and Deep Learning conference. Springer, Cham, 2019.
        value  = (self.spectral_radius / np.sqrt(self.units)) * np.sqrt(3)#(6/np.sqrt(12))
        #
        #value  = (self.spectral_radius / np.sqrt(self.units)) * (6/np.sqrt(12))
        W = tf.random.uniform(shape = (self.units, self.units), minval = -value,maxval = value)
        self.recurrent_kernel = W
        
        #build the input weight matrix
        self.kernel = tf.random.uniform(shape = (input_shape[-1], self.units), minval = -self.input_scaling, maxval = self.input_scaling)
        
        #bias vector
        self.bias = tf.random.uniform(shape = (self.units,), minval = -self.bias_scaling, maxval = self.bias_scaling)
        
        #build the orthogonal matrix modulating the residual connections
        I = tf.linalg.eye(self.units)
        if (self.o_type == 'random'):
            self.orthogonal,_ = np.linalg.qr(2*np.random.rand(self.units,self.units)-1)
            #initializer = tf.keras.initializers.Orthogonal()
            #self.orthogonal = initializer(shape = (self.units, self.units))
        if (self.o_type == 'identity'):
            self.orthogonal = I
        if (self.o_type == 'ring'):
            PO = tf.concat([I[:,-1:],I[:,0:-1]],axis = 1)
            self.orthogonal  = PO
        self.orthogonal = self.orthogonal * self.alpha
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]

        input_part = tf.matmul(inputs, self.kernel)
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel)
        state_part_residual = tf.matmul(prev_output, self.orthogonal)
        if self.activation!=None:
            output = state_part_residual + self.activation(input_part+self.bias+state_part) * self.beta
        else:
            output = state_part_residual + (input_part+self.bias+state_part) * self.beta
        
        return output, [output]

class ResESN(keras.Model):
    #Implements a Residual Echo State Network for time-series classification problems
    #
    # The architecture comprises a recurrent layer with ResidualReservoirCell,
    # followed by a trainable dense readout layer for classification
    
    def __init__(self, units,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,
                 alpha = 0.5, beta = 0.5,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 o_type = 'random',
                 **kwargs):
        
        super().__init__(**kwargs)
        
        self.reservoir = keras.Sequential([
                    keras.layers.RNN(cell = ResidualReservoirCell(units = units,
                                                          input_scaling = input_scaling,
                                                          bias_scaling = bias_scaling,
                                                          spectral_radius = spectral_radius,
                                                          alpha = alpha, beta = beta,
                                                          o_type = o_type))
        ])
        self.readout = RidgeClassifierCV(alphas = np.logspace(lambda_min,lambda_max,num_lambdas), cv = cv)
        

        
    def call(self, inputs):
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output
    
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        x_train_states = self.reservoir(x)
        self.readout.fit(x_train_states, y)
        
        
    def evaluate(self, x, y):
        x_train_states = self.reservoir(x)
        return self.readout.score(x_train_states,y)

    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        reservoir_states = self.reservoir(inputs)
        output = self.readout.predict(reservoir_states)
        return output 
    

   


### Reservoir Memory Network (RMN) ###

# The RMN architecture comprises two recurrent layers:
# - a first linear reservoir layer (the memory layer) implemented with RingReservoirCell
# - a second non-linear reservoir layer (the reservoir layer) implemented with ReservoirCell_2

class ReservoirCell_2(keras.layers.Layer):
#builds a reservoir as a hidden dynamical layer for a recurrent neural network


    def __init__(self, units, 
                 memory_dim = 100,
                 input_scaling = 1.0, bias_scaling = 1.0,
                 memory_scaling = 1.0, spectral_radius =0.99, 
                 leaky = 1, activation = tf.nn.tanh,
                 **kwargs):
        self.units = units #number of units in the reservoir
        
        self.memory_d = memory_dim #this identifies the first components of the input that enters 
        #this layer from the output of the memory layer
        self.input_d = 0 #this is the dimension of the external input
        self.state_size = units #this is the size of the state of the layer


        self.input_scaling = input_scaling #scaling factor for the input weights
        self.memory_scaling = memory_scaling #scaling factor for the memory weights
        self.bias_scaling = bias_scaling #scaling factor for the bias
        self.spectral_radius = spectral_radius #spectral radius of the recurrent weight matrix
        self.leaky = leaky #leaking rate

        self.activation = activation
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
        #build the recurrent weight matrix
        #uses circular law to determine the values of the recurrent weight matrix
        #rif. paper 
        # Gallicchio, Claudio, Alessio Micheli, and Luca Pedrelli. 
        # "Fast spectral radius initialization for recurrent neural networks."
        # INNS Big Data and Deep Learning conference. Springer, Cham, 2019.
        value  = (self.spectral_radius / np.sqrt(self.units)) * (6/np.sqrt(12))
        W = tf.random.uniform(shape = (self.units, self.units), minval = -value,maxval = value)
        self.recurrent_kernel = W   
        
        #here it is needed to separate the two inputs that enters this layer: memory + external input
        total_input_d = input_shape[-1] #this is the total dimension of the input
        self.input_d = total_input_d - self.memory_d #this is the dimension of the external input
                
        #build the input weight matrix
        self.kernel = tf.random.uniform(shape = (self.input_d, self.units), minval = -self.input_scaling, maxval = self.input_scaling)
        
        #build the memory weight matrix
        self.kernel_memory = tf.random.uniform(shape = (self.memory_d, self.units), minval = -self.memory_scaling, maxval = self.memory_scaling)
                         
        #initialize the bias 
        self.bias = tf.random.uniform(shape = (self.units,), minval = -self.bias_scaling, maxval = self.bias_scaling)
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]
        
        #now separate the inputs into activations from the memory layer (the first self.memory_d values)
        #and activations from the external input (the last self.input_d values)
        
        memory_inputs = inputs[:,:self.memory_d] #this is the input from the memory layer
        external_inputs = inputs[:,self.memory_d:] #this is the input from the external input
                
        input_part1 = tf.matmul(external_inputs, self.kernel) + self.bias #this is the input from the external input
        input_part2 = tf.matmul(memory_inputs, self.kernel_memory) #this is the input from the memory layer

        input_part = input_part1 + input_part2 #this is the total input
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel) #this is the state part

        if self.activation!=None:
            output = prev_output * (1-self.leaky) + self.activation(input_part+ self.bias+ state_part) * self.leaky
        else:
            output = prev_output * (1-self.leaky) + (input_part+ self.bias+ state_part) * self.leaky
        
        return output, [output]
    
    
class RMN(keras.Model): #Reservoir Memory Network
    #Implements a Reservoir Memory Network for time-series classification problems
    # in this version the readout regularization parameter is fixed (not cross-validated)
    
    def __init__(self, 
                 units, #number of units in the non-linear reservoir
                 units_m = 100, #number of units in the linear memory component
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,memory_scaling = 1.0,leaky = 1.0, #parameters of the nonlinear reservoir
                 input_scaling_m = 1., bias_scaling_m = 0.0, spectral_radius_m = 1.0,#parameters of the linear reservoir
                 leaky_m = 1.0,
                 readout_regularizer = 1.0,
                 activation = tf.nn.tanh,
                 **kwargs):
        
        super().__init__(**kwargs)

        
        self.memory = keras.Sequential([
                #linear memory component
                keras.layers.RNN(cell = RingReservoirCell(units = units_m,
                                                        input_scaling = input_scaling_m,
                                                        bias_scaling = bias_scaling_m,
                                                        spectral_radius = spectral_radius_m,
                                                        leaky = leaky_m,
                                                        activation = None), #linear layer
                                    return_sequences = True)
        ])

        self.reservoir = keras.Sequential([
                #nonlinear reservoir
                #properly specify the batch input shape
                keras.layers.RNN(cell = ReservoirCell_2(units = units,
                                                        memory_dim = units_m,  
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        memory_scaling = memory_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky,
                                                        activation=activation))
        ])

            
        self.readout = RidgeClassifier(alpha = readout_regularizer, solver = 'svd')
        self.units = units


        
    def call(self, inputs):
        #memory_reservoir_states = self.memory(inputs)
        reservoir_states = self.reservoir(np.concatenate((self.memory(inputs),inputs), axis = -1))
        output = self.readout.predict(reservoir_states)
        return output
    
    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        #memory_reservoir_states = self.memory(inputs)
        reservoir_states = self.reservoir(np.concatenate((self.memory(inputs),inputs), axis = -1))
        output = self.readout.predict(reservoir_states)
        return output
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        #x_train_states = self.reservoir(x)
        x_train_states = self.reservoir(np.concatenate((self.memory(x),x), axis = -1))
        self.readout.fit(x_train_states, y)

    def evaluate(self, x, y):       
        #memory_reservoir_states = self.memory(x)
        x_train_states = self.reservoir(np.concatenate((self.memory(x),x), axis = -1))
        
        return self.readout.score(x_train_states,y)
    
    
class RMN_readoutCV(keras.Model): #Reservoir Memory Network
    #Implements a Reservoir Memory Network for time-series classification problems
    
    def __init__(self, 
                 units, #number of units in the non-linear reservoir
                 units_m = 100, #number of units in the linear memory component
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,memory_scaling = 1.0,leaky = 1.0, #parameters of the nonlinear reservoir
                 input_scaling_m = 1., bias_scaling_m = 0.0, spectral_radius_m = 1.0,#parameters of the linear reservoir
                 leaky_m = 1.0,
                 activation = tf.nn.tanh,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)

        self.memory = keras.Sequential([
                #linear memory component
                keras.layers.RNN(cell = RingReservoirCell(units = units_m,
                                                        input_scaling = input_scaling_m,
                                                        bias_scaling = bias_scaling_m,
                                                        spectral_radius = spectral_radius_m,
                                                        leaky = leaky_m,
                                                        activation = None), #linear layer
                                    return_sequences = True)
        ])
        self.reservoir = keras.Sequential([
                #nonlinear reservoir
                #properly specify the batch input shape
                keras.layers.RNN(cell = ReservoirCell_2(units = units,
                                                        memory_dim = units_m,  
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        memory_scaling = memory_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky,
                                                        activation=activation))
        ])

            
        self.readout = RidgeClassifierCV(alphas = np.logspace(lambda_min,lambda_max,num_lambdas), cv = cv)
        self.units = units
        self.units_m = units_m

        
    def call(self, inputs):
        reservoir_states = self.reservoir(np.concatenate((self.memory(inputs),inputs), axis = -1))
        output = self.readout.predict(reservoir_states)
        return output
    
    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        reservoir_states = self.reservoir(np.concatenate((self.memory(inputs),inputs), axis = -1))
        output = self.readout.predict(reservoir_states)
        return output
    
    def fit(self, x, y, **kwargs):
        # For all the RC methods, we avoid doing the same reservoir operations at each epoch
        # To this aim, we pre-compute all the states and then we invoke the readout fit method
        x_train_states = self.reservoir(np.concatenate((self.memory(x),x), axis = -1))
        self.readout.fit(x_train_states, y)

    def evaluate(self, x, y):       
        x_train_states = self.reservoir(np.concatenate((self.memory(x),x), axis = -1))
        
        return self.readout.score(x_train_states,y)

