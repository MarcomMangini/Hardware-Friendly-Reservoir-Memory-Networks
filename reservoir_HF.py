import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.linear_model import RidgeClassifierCV 
from reservoir import RingReservoirCell




#### OLD verisons used for the Mackey-Glass activation function on HW


def MackeyGlassActivation_old(inputs):
    a = 2.189
    b = 0.001839
    p = 10.37
    #this step is necessary because on the HW the inputs are clipped to [0,1024]
    inputs = tf.clip_by_value(inputs, 0, 1024)
    #this is the quantization step 
    inputs = tf.round(inputs) 
    #this applies the Mackey-Glass activation function
    activation = a * inputs / (1 + (inputs**p) * b**p) 


    return activation

# @tf.function
def MackeyGlassActivation_ideal_old(inputs):
    a = 2.189
    b = 0.001839
    p = 10.37
    inputs = tf.clip_by_value(inputs, 0, 1024)
    # inputs = tf.round(inputs)

    activation = a * inputs / (1 + (inputs**p) * b**p) 
    activation = tf.clip_by_value(activation, 0, 1024)
    # activation = tf.round(activation)
    return activation
### ------------------------------------------------------------------------------

def MackeyGlassActivation(inputs):
    a = 2.189
    b = 0.001839
    p = 10.37
    
    activation = (a * inputs) / (1 + (inputs**p) * (b**p))   
    return activation



    
class HFReservoirCell(keras.layers.Layer):
    #activation is MackeyGlassActivation by default
    def __init__(self, units, 
                 input_scaling = 1.0, bias_scaling = 1.0,
                 spectral_radius =0.99, 
                 noise_size = 5,
                 first = True,
                 leaky = 1.0,
                 **kwargs):
        self.units = units
        self.state_size = units
        self.input_scaling = input_scaling
        self.bias_scaling = bias_scaling
        self.spectral_radius = spectral_radius
        self.noise_size = noise_size
        self.leaky = leaky


        self.first = first #True if this is the first reservoir layer in the network

        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
              
        #build the recurrent weight matrix
        I = tf.linalg.eye(self.units)
        W = self.spectral_radius * tf.concat([I[:,-1:],I[:,0:-1]],axis = 1)
        self.recurrent_kernel = W        

        #build the input weight matrix
        if (self.first):
            self.kernel = tf.random.uniform(shape = (input_shape[-1], self.units), minval = -self.input_scaling, maxval = self.input_scaling)
        else:
            self.kernel = tf.linalg.eye(input_shape[-1]) * self.input_scaling
        
        #the bias is initialized to be a vector of elements with fixed values: self.bias_scaling
        self.bias = tf.ones(shape = (self.units,)) * self.bias_scaling
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]

        input_part = tf.matmul(inputs, self.kernel) + self.bias
        state_part = tf.matmul(prev_output, self.recurrent_kernel)

        
        # generate a random noisy term from a normal distribution
        
        noise = tf.random.normal(shape = (self.units,), mean = 0.0, stddev = self.noise_size )

        # steps
        z = input_part + state_part
        q = tf.clip_by_value(z, 0, 1024)
        q = tf.round(q)
        r = MackeyGlassActivation(q)+noise
        h = tf.clip_by_value(r, 0, 1024)
        output = tf.round(h)

        output_l = prev_output * (1-self.leaky) + output * self.leaky

        return output_l, [output_l]   

class HFESN_readoutCV(keras.Model):
    #
    def __init__(self, units,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,
                 leaky = 1.0,
                 noise_size = 5,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        self.reservoir = keras.Sequential([
                keras.layers.RNN(cell = HFReservoirCell(units = units,
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky,
                                                        noise_size = noise_size))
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
        x_states = self.reservoir(x)
        return self.readout.score(x_states,y)
    
    
    

class HFReservoirCell_ideal(keras.layers.Layer):
    #version of the HF reservoir cell without noise and rounding 
    def __init__(self, units, 
                 input_scaling = 1.0, bias_scaling = 1.0,
                 spectral_radius =0.99, 
                 leaky = 1.0,
                 first = True,
                 **kwargs):
        self.units = units
        self.state_size = units
        self.input_scaling = input_scaling
        self.bias_scaling = bias_scaling
        self.spectral_radius = spectral_radius
        self.leaky = leaky


        self.first = first #True if this is the first reservoir layer in the network

        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
              
        #build the recurrent weight matrix
        I = tf.linalg.eye(self.units)
        W = self.spectral_radius * tf.concat([I[:,-1:],I[:,0:-1]],axis = 1)
        self.recurrent_kernel = W        

        #build the input weight matrix
        if (self.first):
            self.kernel = tf.random.uniform(shape = (input_shape[-1], self.units), minval = -self.input_scaling, maxval = self.input_scaling)
        else:
            self.kernel = tf.linalg.eye(input_shape[-1]) * self.input_scaling
        
        #the bias is initialized to be a vector of elements with fixed values: self.bias_scaling
        self.bias = tf.ones(shape = (self.units,)) * self.bias_scaling
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]

        input_part = tf.matmul(inputs, self.kernel) + self.bias
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel)

        # steps
        z = input_part + state_part
        q = tf.clip_by_value(z, 0, 1024)
        r = MackeyGlassActivation(q) # no noise
        h = tf.clip_by_value(r, 0, 1024)
        output = h
        output_l = prev_output * (1-self.leaky) + output * self.leaky

        
        return output_l, [output_l]       

class HFESN_readoutCV_ideal(keras.Model):
    #
    def __init__(self, units,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,
                 leaky = 1.0,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        
        self.reservoir = keras.Sequential([
                keras.layers.RNN(cell = HFReservoirCell_ideal(units = units,
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky
                                                        ))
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
    
class HFDeepESN_readoutCV(keras.Model):
    #

    def __init__(self, units,
                 num_layers = 3,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9, inter_scaling = 1.0,
                 leaky = 1.0,
                 noise_size = 5,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        #finds how many units are needed in each layer
        units_per_layer = int(units/num_layers)#
        self.actual_units = units_per_layer * num_layers
        
        
        self.reservoir = keras.Sequential([
                    keras.layers.RNN(cell = HFReservoirCell(units = units_per_layer,
                                                            input_scaling = input_scaling,
                                                            bias_scaling = bias_scaling,
                                                            spectral_radius = spectral_radius,
                                                            leaky= leaky,
                                                            noise_size=noise_size, first = True),
                                    return_sequences = True, return_state = False)
        ])

        #adds the pipeline of reservoir layers into the architecture
        #notice that all the layers share the same value of the spectral radius and of the bias scaling
        #the first layer is featured by an input scaling, while the other layers have an inter_scaling
        for i in range(num_layers-2):
            self.reservoir.add(
                keras.layers.RNN(cell = HFReservoirCell(units = units_per_layer,
                                                            input_scaling = inter_scaling,
                                                            bias_scaling = bias_scaling,
                                                            spectral_radius = spectral_radius,
                                                            leaky= leaky,
                                                            noise_size=noise_size, first = False),
                                return_sequences = True, return_state = False)
            )
        self.reservoir.add(
            keras.layers.RNN(cell = HFReservoirCell(units = units_per_layer,
                                                        input_scaling = inter_scaling,
                                                        bias_scaling = bias_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky= leaky,
                                                        noise_size=noise_size, first = False),
                            return_sequences = False)
        )
        
            
        self.readout = RidgeClassifierCV(alphas = np.logspace(lambda_min,lambda_max,num_lambdas), cv = cv)
        self.units = units


        
    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        x = inputs
        for i in range(len(self.reservoir.layers)-1):
            allstates= self.reservoir.layers[i](x)
            r = allstates[:,-1,:]
            if (i==0):
                reservoir_states = r
            else:
                reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
            x = allstates
        r = self.reservoir.layers[-1](x)
        reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
        output = self.readout.predict(reservoir_states)
        return output   
        
    def call(self, inputs):       
        x = inputs
        for i in range(len(self.reservoir.layers)-1):
            #allstates,r = self.reservoir.layers[i](x)
            allstates = self.reservoir.layers[i](x)
            r = allstates[:,-1,:]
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
            #allstates,r = self.reservoir.layers[i](xr)
            allstates = self.reservoir.layers[i](xr)
            if (i==0):
                x_train_states = allstates[:,-1,:]
                #x_train_states = r
            else:
                x_train_states = np.concatenate((x_train_states,allstates[:,-1,:]), axis = 1)
                #x_train_states = np.concatenate((x_train_states,r), axis = 1)
            xr = allstates
        r = self.reservoir.layers[-1](xr)
        x_train_states = np.concatenate((x_train_states,r), axis = 1)
        self.readout.fit(x_train_states, y)
        
    def evaluate(self, x, y):
        xr = x
        for i in range(len(self.reservoir.layers)-1):
            #allstates,r = self.reservoir.layers[i](xr)
            allstates = self.reservoir.layers[i](xr)
            r = allstates[:,-1,:]
            if (i==0):
                x_train_states = r
            else:
                x_train_states = np.concatenate((x_train_states,r), axis = 1)
            xr = allstates
        r = self.reservoir.layers[-1](xr)
        x_train_states = np.concatenate((x_train_states,r), axis = 1)
        return self.readout.score(x_train_states,y)

    

class HFDeepESN_readoutCV_ideal(keras.Model):
    #

    def __init__(self, units,
                 num_layers = 3,
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9, inter_scaling = 1.0,
                 leaky = 1.0,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        #finds how many units are needed in each layer
        units_per_layer = int(units/num_layers)#int(np.floor(units / num_layers))
        self.actual_units = units_per_layer * num_layers
        
        
        self.reservoir = keras.Sequential([
                    keras.layers.RNN(cell = HFReservoirCell_ideal(units = units_per_layer,
                                                            input_scaling = input_scaling,
                                                            bias_scaling = bias_scaling,
                                                            spectral_radius = spectral_radius,
                                                            leaky = leaky,
                                                            first = True),
                                    return_sequences = True, return_state = False)
        ])

        #adds the pipeline of reservoir layers into the architecture
        #notice that all the layers share the same value of the spectral radius and of the bias scaling
        #the first layer is featured by an input scaling, while the other layers have an inter_scaling
        for i in range(num_layers-2):
            self.reservoir.add(
                keras.layers.RNN(cell = HFReservoirCell_ideal(units = units_per_layer,
                                                            input_scaling = inter_scaling,
                                                            bias_scaling = bias_scaling,
                                                            spectral_radius = spectral_radius,
                                                            leaky= leaky,
                                                            first = False),
                                return_sequences = True, return_state = False)
            )
        self.reservoir.add(
            keras.layers.RNN(cell = HFReservoirCell_ideal(units = units_per_layer,
                                                        input_scaling = inter_scaling,
                                                        bias_scaling = bias_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky= leaky,
                                                        first = False),
                            return_sequences = False)
        )
        
            
        self.readout = RidgeClassifierCV(alphas = np.logspace(lambda_min,lambda_max,num_lambdas), cv = cv)
        self.units = units


        
    def compute_output(self, inputs):
        #calculate the reservoir states and the corresponding output of the model
        x = inputs
        for i in range(len(self.reservoir.layers)-1):
            allstates= self.reservoir.layers[i](x)
            r = allstates[:,-1,:]
            if (i==0):
                reservoir_states = r
            else:
                reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
            x = allstates
        r = self.reservoir.layers[-1](x)
        reservoir_states = np.concatenate((reservoir_states,r), axis = 1)
        output = self.readout.predict(reservoir_states)
        return output   
        
    def call(self, inputs):       
        x = inputs
        for i in range(len(self.reservoir.layers)-1):
            #allstates,r = self.reservoir.layers[i](x)
            allstates = self.reservoir.layers[i](x)
            r = allstates[:,-1,:]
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
            #allstates,r = self.reservoir.layers[i](xr)
            allstates = self.reservoir.layers[i](xr)
            if (i==0):
                x_train_states = allstates[:,-1,:]
                #x_train_states = r
            else:
                x_train_states = np.concatenate((x_train_states,allstates[:,-1,:]), axis = 1)
                #x_train_states = np.concatenate((x_train_states,r), axis = 1)
            xr = allstates
        r = self.reservoir.layers[-1](xr)
        x_train_states = np.concatenate((x_train_states,r), axis = 1)
        self.readout.fit(x_train_states, y)
        
    def evaluate(self, x, y):
        xr = x
        for i in range(len(self.reservoir.layers)-1):
            #allstates,r = self.reservoir.layers[i](xr)
            allstates = self.reservoir.layers[i](xr)
            r = allstates[:,-1,:]
            if (i==0):
                x_train_states = r
            else:
                x_train_states = np.concatenate((x_train_states,r), axis = 1)
            xr = allstates
        r = self.reservoir.layers[-1](xr)
        x_train_states = np.concatenate((x_train_states,r), axis = 1)
        return self.readout.score(x_train_states,y)

    

### Base organization of the code for the HF-RMN

class HFReservoirCell_2_dense(keras.layers.Layer):
    #the HW-friendly reservoir for the non-linear cell
    def __init__(self, units, 
                 memory_dim = 100,
                 input_scaling = 1.0, bias_scaling = 1.0,
                 memory_scaling = 1.0, spectral_radius =0.99, 
                 leaky = 1, 
                 noise_size = 5,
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

        self.noise_size = noise_size
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
        #build the recurrent weight matrix: ring-shape
        I = tf.linalg.eye(self.units)
        W = self.spectral_radius * tf.concat([I[:,-1:],I[:,0:-1]],axis = 1)
        self.recurrent_kernel = W        

        #here it is needed to separate the two inputs that enters this layer: memory + external input
        total_input_d = input_shape[-1] #this is the total dimension of the input


        self.input_d = total_input_d - self.memory_d #this is the dimension of the external input
                
        #build the input weight matrix
        self.kernel = tf.random.uniform(shape = (self.input_d, self.units), minval = -self.input_scaling, maxval = self.input_scaling)

        #build the memory weight matrix (especially here some variations could be done - e.g., sparse connections as in the paper of HFESN)
        self.kernel_memory = tf.random.uniform(shape = (self.memory_d, self.units), minval = -self.memory_scaling, maxval = self.memory_scaling)
        # e.g., it could be a scaled identity matrix
        # self.kernel_memory = tf.linalg.eye(self.memory_d, self.units) * self.memory_scaling
        
        #the bias is initialized to be a vector of elements with fixed values: self.bias_scaling
        self.bias = tf.ones(shape = (self.units,)) * self.bias_scaling
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]
        
        #now separate the inputs into activations from the memory layer (the first self.memory_d values)
        #and activations from the external input (the last self.input_d values)
        
        memory_inputs = inputs[:,:self.memory_d] #this is the input from the memory layer
        external_inputs = inputs[:,self.memory_d:] #this is the input from the external input

        # print(inputs.shape)
        # print(external_inputs.shape)
        # print(memory_inputs.shape)
        # input("stop")

                
        input_part1 = tf.matmul(external_inputs, self.kernel) + self.bias #this is the input from the external input
        input_part2 = tf.matmul(memory_inputs, self.kernel_memory) #this is the input from the memory layer

        input_part = input_part1 + input_part2 #this is the total input
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel) #this is the state part

        noise = tf.random.normal(shape = (self.units,), mean = 0.0, stddev = self.noise_size )

        # steps
        z = input_part + state_part
        q = tf.clip_by_value(z, 0, 1024)
        q = tf.round(q)
        r = MackeyGlassActivation(q)+noise
        h = tf.clip_by_value(r, 0, 1024)
        output = tf.round(h)

        output_l = prev_output * (1-self.leaky) + output * self.leaky
        
        return output_l, [output_l] 

class HFReservoirCell_2_sparse(keras.layers.Layer):
    #the HW-friendly reservoir for the non-linear cell
    def __init__(self, units, 
                 memory_dim = 100,
                 input_scaling = 1.0, bias_scaling = 1.0,
                 memory_scaling = 1.0, spectral_radius =0.99, 
                 leaky = 1, 
                 noise_size = 5,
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

        self.noise_size = noise_size
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
        #build the recurrent weight matrix: ring-shape
        I = tf.linalg.eye(self.units)
        W = self.spectral_radius * tf.concat([I[:,-1:],I[:,0:-1]],axis = 1)
        self.recurrent_kernel = W        

        #here it is needed to separate the two inputs that enters this layer: memory + external input
        total_input_d = input_shape[-1] #this is the total dimension of the input


        self.input_d = total_input_d - self.memory_d #this is the dimension of the external input
                
        #build the input weight matrix
        self.kernel = tf.random.uniform(shape = (self.input_d, self.units), minval = -self.input_scaling, maxval = self.input_scaling)

        #build the memory weight matrix (especially here some variations could be done - e.g., sparse connections as in the paper of HFESN)
        #self.kernel_memory = tf.random.uniform(shape = (self.memory_d, self.units), minval = -self.memory_scaling, maxval = self.memory_scaling)
        # e.g., it could be a scaled identity matrix
        # self.kernel_memory = tf.linalg.eye(self.memory_d, self.units) * self.memory_scaling

        if(self.memory_d == self.units): #Case where memory and computation are equal to the identity matrix I
            self.kernel_memory = tf.linalg.eye(self.memory_d, self.units) * self.memory_scaling
            
        elif(self.memory_d < self.units): #Case where memory is less than computation, hence a cyclic one-to-one mapping
            indici= [[i % self.memory_d,i] for i in range(self.units)]
            pesi = tf.ones(self.units) * self.memory_scaling
            self.kernel_memory = tf.scatter_nd(indici, pesi, shape=(self.memory_d, self.units))
            
        else:
            indici= [[i,i % self.units] for i in range(self.memory_d)]
            pesi = tf.ones(self.memory_d) * self.memory_scaling
            self.kernel_memory = tf.scatter_nd(indici, pesi, shape=(self.memory_d, self.units))
             
        #the bias is initialized to be a vector of elements with fixed values: self.bias_scaling
        self.bias = tf.ones(shape = (self.units,)) * self.bias_scaling
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]
        
        #now separate the inputs into activations from the memory layer (the first self.memory_d values)
        #and activations from the external input (the last self.input_d values)
        
        memory_inputs = inputs[:,:self.memory_d] #this is the input from the memory layer
        external_inputs = inputs[:,self.memory_d:] #this is the input from the external input

        # print(inputs.shape)
        # print(external_inputs.shape)
        # print(memory_inputs.shape)
        # input("stop")

                
        input_part1 = tf.matmul(external_inputs, self.kernel) + self.bias #this is the input from the external input
        input_part2 = tf.matmul(memory_inputs, self.kernel_memory) #this is the input from the memory layer

        input_part = input_part1 + input_part2 #this is the total input
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel) #this is the state part

        noise = tf.random.normal(shape = (self.units,), mean = 0.0, stddev = self.noise_size )

        # steps
        z = input_part + state_part
        q = tf.clip_by_value(z, 0, 1024)
        q = tf.round(q)
        r = MackeyGlassActivation(q)+noise
        h = tf.clip_by_value(r, 0, 1024)
        output = tf.round(h)

        output_l = prev_output * (1-self.leaky) + output * self.leaky
        
        return output_l, [output_l] 
        
class HFReservoirCell_2_dense_ideal(keras.layers.Layer):
    #the HW-friendly reservoir for the non-linear cell
    def __init__(self, units, 
                 memory_dim = 100,
                 input_scaling = 1.0, bias_scaling = 1.0,
                 memory_scaling = 1.0, spectral_radius =0.99, 
                 leaky = 1, 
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

        
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
        #build the recurrent weight matrix: ring-shape
        I = tf.linalg.eye(self.units)
        W = self.spectral_radius * tf.concat([I[:,-1:],I[:,0:-1]],axis = 1)
        self.recurrent_kernel = W        

        #here it is needed to separate the two inputs that enters this layer: memory + external input
        total_input_d = input_shape[-1] #this is the total dimension of the input


        self.input_d = total_input_d - self.memory_d #this is the dimension of the external input
                
        #build the input weight matrix
        self.kernel = tf.random.uniform(shape = (self.input_d, self.units), minval = -self.input_scaling, maxval = self.input_scaling)

        #build the memory weight matrix (especially here some variations could be done - e.g., sparse connections as in the paper of HFESN)
        self.kernel_memory = tf.random.uniform(shape = (self.memory_d, self.units), minval = -self.memory_scaling, maxval = self.memory_scaling)
        # e.g., it could be a scaled identity matrix
        # self.kernel_memory = tf.linalg.eye(self.memory_d, self.units) * self.memory_scaling
        
        #the bias is initialized to be a vector of elements with fixed values: self.bias_scaling
        self.bias = tf.ones(shape = (self.units,)) * self.bias_scaling
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]
        
        #now separate the inputs into activations from the memory layer (the first self.memory_d values)
        #and activations from the external input (the last self.input_d values)
        
        memory_inputs = inputs[:,:self.memory_d] #this is the input from the memory layer
        external_inputs = inputs[:,self.memory_d:] #this is the input from the external input

        # print(inputs.shape)
        # print(external_inputs.shape)
        # print(memory_inputs.shape)
        # input("stop")

                
        input_part1 = tf.matmul(external_inputs, self.kernel) + self.bias #this is the input from the external input
        input_part2 = tf.matmul(memory_inputs, self.kernel_memory) #this is the input from the memory layer

        input_part = input_part1 + input_part2 #this is the total input
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel) #this is the state part

        # steps
        z = input_part + state_part
        q = tf.clip_by_value(z, 0, 1024)
        r = MackeyGlassActivation(q)
        h = tf.clip_by_value(r, 0, 1024)
       

        output_l = prev_output * (1-self.leaky) + h * self.leaky
        
        return output_l, [output_l] 

class HFReservoirCell_2_sparse_ideal(keras.layers.Layer):
    #the HW-friendly reservoir for the non-linear cell
    def __init__(self, units, 
                 memory_dim = 100,
                 input_scaling = 1.0, bias_scaling = 1.0,
                 memory_scaling = 1.0, spectral_radius =0.99, 
                 leaky = 1, 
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

        
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        
        #build the recurrent weight matrix: ring-shape
        I = tf.linalg.eye(self.units)
        W = self.spectral_radius * tf.concat([I[:,-1:],I[:,0:-1]],axis = 1)
        self.recurrent_kernel = W        

        #here it is needed to separate the two inputs that enters this layer: memory + external input
        total_input_d = input_shape[-1] #this is the total dimension of the input


        self.input_d = total_input_d - self.memory_d #this is the dimension of the external input
                
        #build the input weight matrix
        self.kernel = tf.random.uniform(shape = (self.input_d, self.units), minval = -self.input_scaling, maxval = self.input_scaling)

        #build the memory weight matrix (especially here some variations could be done - e.g., sparse connections as in the paper of HFESN)
        #self.kernel_memory = tf.random.uniform(shape = (self.memory_d, self.units), minval = -self.memory_scaling, maxval = self.memory_scaling)
        # e.g., it could be a scaled identity matrix
        # self.kernel_memory = tf.linalg.eye(self.memory_d, self.units) * self.memory_scaling
        if(self.memory_d == self.units): #Case where memory and computation are equal to the identity matrix I
            self.kernel_memory = tf.linalg.eye(self.memory_d, self.units) * self.memory_scaling

        elif(self.memory_d < self.units): #Case where memory is less than computation, hence a cyclic one-to-one mapping
            indici= [[i % self.memory_d,i] for i in range(self.units)]
            pesi = tf.ones(self.units) * self.memory_scaling
            self.kernel_memory = tf.scatter_nd(indici, pesi, shape=(self.memory_d, self.units))

        else:
            indici= [[i,i % self.units] for i in range(self.memory_d)]
            pesi = tf.ones(self.memory_d) * self.memory_scaling
            self.kernel_memory = tf.scatter_nd(indici, pesi, shape=(self.memory_d, self.units))

        #the bias is initialized to be a vector of elements with fixed values: self.bias_scaling
        self.bias = tf.ones(shape = (self.units,)) * self.bias_scaling
        
        self.built = True


    def call(self, inputs, states):
        prev_output = states[0]
        
        #now separate the inputs into activations from the memory layer (the first self.memory_d values)
        #and activations from the external input (the last self.input_d values)
        
        memory_inputs = inputs[:,:self.memory_d] #this is the input from the memory layer
        external_inputs = inputs[:,self.memory_d:] #this is the input from the external input

        # print(inputs.shape)
        # print(external_inputs.shape)
        # print(memory_inputs.shape)
        # input("stop")

                
        input_part1 = tf.matmul(external_inputs, self.kernel) + self.bias #this is the input from the external input
        input_part2 = tf.matmul(memory_inputs, self.kernel_memory) #this is the input from the memory layer

        input_part = input_part1 + input_part2 #this is the total input
        
        state_part = tf.matmul(prev_output, self.recurrent_kernel) #this is the state part

        # steps
        z = input_part + state_part
        q = tf.clip_by_value(z, 0, 1024)
        r = MackeyGlassActivation(q)
        h = tf.clip_by_value(r, 0, 1024)
       

        output_l = prev_output * (1-self.leaky) + h * self.leaky
        
        return output_l, [output_l] 
      

class HFRMN_readoutCV_dense(keras.Model): #Hardware-friendly Reservoir Memory Network
    #Implements an Hardware-friendly Reservoir Memory Network for time-series classification problems
    
    def __init__(self, 
                 units, #number of units in the non-linear reservoir
                 units_m = 100, #number of units in the linear memory component
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,memory_scaling = 1.0,leaky = 1.0, #parameters of the nonlinear reservoir
                 input_scaling_m = 1., bias_scaling_m = 0.0, spectral_radius_m = 1.0,#parameters of the linear reservoir
                 leaky_m = 1.0,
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
                keras.layers.RNN(cell = HFReservoirCell_2_dense(units = units,
                                                        memory_dim = units_m,  
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        memory_scaling = memory_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky))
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

class HFRMN_readoutCV_dense_ideal(keras.Model): #Hardware-friendly Reservoir Memory Network
    #Implements an Hardware-friendly Reservoir Memory Network for time-series classification problems
    
    def __init__(self, 
                 units, #number of units in the non-linear reservoir
                 units_m = 100, #number of units in the linear memory component
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,memory_scaling = 1.0,leaky = 1.0, #parameters of the nonlinear reservoir
                 input_scaling_m = 1., bias_scaling_m = 0.0, spectral_radius_m = 1.0,#parameters of the linear reservoir
                 leaky_m = 1.0,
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
                keras.layers.RNN(cell = HFReservoirCell_2_dense_ideal(units = units,
                                                        memory_dim = units_m,  
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        memory_scaling = memory_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky))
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

class HFRMN_readoutCV_sparse(keras.Model): #Hardware-friendly Reservoir Memory Network
    #Implements an Hardware-friendly Reservoir Memory Network for time-series classification problems
    
    def __init__(self, 
                 units, #number of units in the non-linear reservoir
                 units_m = 100, #number of units in the linear memory component
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,memory_scaling = 1.0,leaky = 1.0, #parameters of the nonlinear reservoir
                 input_scaling_m = 1., bias_scaling_m = 0.0, spectral_radius_m = 1.0,#parameters of the linear reservoir
                 leaky_m = 1.0,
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
                keras.layers.RNN(cell = HFReservoirCell_2_sparse(units = units,
                                                        memory_dim = units_m,  
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        memory_scaling = memory_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky))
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

class HFRMN_readoutCV_sparse_ideal(keras.Model): #Hardware-friendly Reservoir Memory Network
    #Implements an Hardware-friendly Reservoir Memory Network for time-series classification problems
    
    def __init__(self, 
                 units, #number of units in the non-linear reservoir
                 units_m = 100, #number of units in the linear memory component
                 input_scaling = 1., bias_scaling = 1.0, spectral_radius = 0.9,memory_scaling = 1.0,leaky = 1.0, #parameters of the nonlinear reservoir
                 input_scaling_m = 1., bias_scaling_m = 0.0, spectral_radius_m = 1.0,#parameters of the linear reservoir
                 leaky_m = 1.0,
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
                keras.layers.RNN(cell = HFReservoirCell_2_sparse_ideal(units = units,
                                                        memory_dim = units_m,  
                                                        input_scaling = input_scaling,
                                                        bias_scaling = bias_scaling,
                                                        memory_scaling = memory_scaling,
                                                        spectral_radius = spectral_radius,
                                                        leaky = leaky))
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

###### OTHER MODELS USED FOR COMPARISON #######

#### Memristive-friendly ESN (MF-ESN) ######

from math import e

def scale_z(z, p):
    return (1.15-0.35) * (1 / (1 + np.exp(-z*p))) + 0.35

class MFReservoirCell(keras.layers.Layer):
    # Reservoir Cell of Memristive-Friendly ESN (MF-ESN)

    def __init__(self,  
                 units, dt=1, kd0=0.5, etap=10, etad=1, alpha=1.0,
                 memory_factor = 0.9, 
                 kp0= 0.0001, 
                 activation = tf.nn.tanh,
                input_scaling = 1.0, bias_scaling = 1.0, gamma = 1.0, p = 1.0,
                 **kwargs):
        
        self.units = units 
        self.state_size = units
        self.memory_factor = memory_factor  # desired memory factor (spectral radius)
        self.activation = activation

        self.dt = dt
        self.kp0 = kp0
        self.kd0 = kd0
        self.etap = etap
        self.etad = etad
        self.alpha = alpha #this hyperparameter is not used and is set always to 1.0 (represents the scaling of the total input to the neurons)
        self.gamma = gamma
        self.p = p

        self.input_scaling = input_scaling
        self.bias_scaling = bias_scaling

        super().__init__(**kwargs)
        
    def build(self, input_shape):

        #build the recurrent weight matrix
        #uses circular law to determine the values of the recurrent weight matrix
        #rif. paper 
        # Gallicchio, Claudio, Alessio Micheli, and Luca Pedrelli. 
        # "Fast spectral radius initialization for recurrent neural networks."
        # INNS Big Data and Deep Learning conference. Springer, Cham, 2019.
        value  = (self.memory_factor / np.sqrt(self.units)) * (6/np.sqrt(12))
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

        z = (input_part + state_part + self.bias)
        z = scale_z(z, self.p)
        q = (self.kp0*e**(self.etap*z*self.alpha) + self.kd0*e**(-self.etad*z*self.alpha)) * prev_output
        r = self.kp0*e**(self.etap*z*self.alpha) - q
        output = self.dt * r + self.gamma*prev_output
        
        return output, [output]
    


class MFcv(keras.Model):
    # Implements a Memristive-Friendly ESN model (MF-ESN) for time-series classification problems
    #
    # The architecture comprises a recurrent layer with MFReservoirCell,
    # followed by a trainable readout layer for classification
    
    def __init__(self, units, dt, kp0 = 0.0001, kd0 = 0.5, etap = 10, etad = 1, input_scaling = 1.0, bias_scaling = 1.0, memory_factor = 0.9,
                 alpha = 1.0, gamma=1.0, p=1.0,
                 cv = None, lambda_min = -5, lambda_max = 2, num_lambdas = 8,
                 **kwargs):
        
        super().__init__(**kwargs)
        
        self.reservoir = keras.Sequential([
                    keras.layers.RNN(cell = MFReservoirCell(units = units, dt = dt, kp0 = kp0, kd0 = kd0, etap = etap, etad = etad,
                                                          input_scaling = input_scaling,
                                                          bias_scaling = bias_scaling,
                                                          memory_factor = memory_factor, 
                                                          alpha=alpha, gamma=gamma, p=p))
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
    


