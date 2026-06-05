import os
os.environ["CUDA_VISIBLE_DEVICES"]="2" 
from reservoir import *
from reservoir_HF import *
#from reservoir import *
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
from time import time, strftime, localtime
from sklearn.model_selection import train_test_split
from keras.datasets import mnist, fashion_mnist
from aeon.datasets import load_classification
from codecarbon import EmissionsTracker
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Input
import re
from sklearn.metrics import accuracy_score
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping



#from aeon.datasets import load_classification

# this is used to tell keras which GPU to use in case of multiple GPUs
# if there are no GPUs, this line has no effect
# (and can be modified as needed or removed)


def ESN_experiment_classification(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = '', #suffix to be added to the model type
                ):
    model_type = 'ESN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    # there is a set of files used to store the results
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    accuracy_val_filename = os.path.join(results_path,'accuracy_val_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        # num_units is fixed
        num_units = Nh_model_selection # the number of units in the non-linear reservoir for the model selection phase

        #the following are explored
        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling']

        # --- model selection start ---
        best_val_score = 0 # for classification, higher is better

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms): # num_guesses_ms times to average out randomness (on each reservoir instantiation with the same configuration)
                model = ESN_readoutCV(num_units, 
                        leaky = leaky,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        spectral_radius= spectral_radius, 
                        cv = None)
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):

                best_leaky = leaky
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius))
                if val_score == 1.0:
                    break #early stopping if perfect accuracy is achieved
            
        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius ), f)
        
        with open(accuracy_val_filename, 'wb') as f:
            pickle.dump(best_val_score, f)
        
        print('Selected hyper-parameters:')
        print('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}\n'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius))

        #now set the hyper-parameters for the test phase
        leaky = best_leaky
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        
    
    elif hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        leaky = hyperparameters_test['leaky']
        input_scaling = hyperparameters_test['input_scaling']
        bias_scaling = hyperparameters_test['bias_scaling']
        spectral_radius = hyperparameters_test['spectral_radius']
    
    else:
        
        if os.path.exists(selected_hyperparameters_filename):
            print(f"--> Nessun parametro fornito. Carico i parametri salvati da: {selected_hyperparameters_filename}")
            with open(selected_hyperparameters_filename, 'rb') as f:               
                best_leaky, ms_num_units, best_input_scaling, best_bias_scaling, best_spectral_radius = pickle.load(f)
            
            leaky = best_leaky
            input_scaling = best_input_scaling
            bias_scaling = best_bias_scaling
            spectral_radius = best_spectral_radius
        else:
            
            raise FileNotFoundError(f"ERRORE: Nessun parametro fornito alla funzione e file {selected_hyperparameters_filename} non trovato!")
        
        if os.path.exists(accuracy_val_filename):
                with open(accuracy_val_filename, 'rb') as f:
                    best_val_score = pickle.load(f)
                print(f"--> Validation Accuracy caricata: {best_val_score}")
        else:
                best_val_score = "N/A (File val_score non trovato)"

    #otherwise use the hyper-parameters found during model selection in a previous step
    
    print('Using the following hyper-parameters:')
    print('leaky = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}'.format(leaky, input_scaling, bias_scaling, spectral_radius))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    acc_tr = []
    output_ts = [] #output of the model on the test set
    output_tr = []
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        acc_tr.append([])
        output_ts.append([])
        output_tr.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        

        energy_tr_list = []
        co2_tr_list = []
        energy_ts_list = []
        co2_ts_list = []

        for i in range(num_guesses):
            model = ESN_readoutCV(num_units, leaky = leaky,input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, 
                            cv = None)
            
            tracker_tr = EmissionsTracker(project_name=f"ESN_Train_guess_{i}", log_level="error",save_to_file=False)
            tracker_tr.start()
            initial_time_tr = time()

            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            tracker_tr.stop()
            energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
            co2_tr_list.append(tracker_tr.final_emissions_data.emissions)
            
            y_pred_train = model.compute_output(x_train_all)
            acc_train = model.evaluate(x_train_all, y_train_all)
            
            output_tr[-1].append(y_pred_train)
            acc_tr[-1].append(acc_train)

            
            ##inizializzo tracker test          
            tracker_ts = EmissionsTracker(project_name=f"ESN_Test_guess_{i}", log_level="error",save_to_file=False)
            tracker_ts.start()
            initial_time_ts = time()
            
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)

            tracker_ts.stop()
            energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
            co2_ts_list.append(tracker_ts.final_emissions_data.emissions)

            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- Accurancy (VAL): {}'.format(best_val_score))
        print('----- Accuracy (TR): MEAN {} STD {}'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #print('trainable parameters = {}'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- Accurancy (VAL): {}\n'.format(best_val_score))
        results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
  
        
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()



def DeepESN_experiment_classification(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   num_layers = 2, #number of layers in the deep ESN
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = '', #suffix to be added to the model type
    ):
    model_type = 'DeepESN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        num_units = Nh_model_selection # the number of units in the reservoir for the model selection phase

        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling']
        inter_scaling_values = hyperparameters_model_selection['inter_scaling']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling']

        # --- model selection start ---
        best_val_score = 0

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            inter_scaling = inter_scaling_values[np.random.randint(low = 0, high=len(inter_scaling_values))]
            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms):
                model = DeepESN_readoutCV(num_units, 
                        num_layers = num_layers,
                        leaky = leaky,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        spectral_radius= spectral_radius, 
                        inter_scaling = inter_scaling,
                        cv = None)
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):
                best_leaky = leaky
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_inter_scaling = inter_scaling
                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}'.
                      format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling))
                if val_score == 1.0:
                    break #early stopping if perfect score is achieved
            #else:
            #    print('{} - Score = {}'.format(i,val_score)) #print the score of the current configuration
        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling), f)
        print('Selected hyper-parameters:')
        print('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}'
              .format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}\n'.
                             format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling))

        #now set the hyper-parameters for the test phase
        leaky = best_leaky
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        inter_scaling = best_inter_scaling
        
    
    if hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        leaky = hyperparameters_test['leaky']
        input_scaling = hyperparameters_test['input_scaling']
        bias_scaling = hyperparameters_test['bias_scaling']
        spectral_radius = hyperparameters_test['spectral_radius']
        inter_scaling = hyperparameters_test['inter_scaling']
        
    #otherwise use the hyper-parameters found during model selection
    
    print('Using the following hyper-parameters:')
    print('leaky = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}'.
          format(leaky, input_scaling, bias_scaling, spectral_radius, inter_scaling))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    output_ts = [] #output of the model on the test set
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        output_ts.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        

        for i in range(num_guesses):
            model = DeepESN_readoutCV(num_units, leaky = leaky,input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, inter_scaling = inter_scaling,
                            cv = None)
            initial_time_tr = time()
            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)
            #calculate the output of the model and required time
            initial_time_ts = time()
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)
            output_ts[-1].append(y_pred)

            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()


def RingDeepESN_experiment_classification(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   num_layers = 2, #number of layers in the deep ESN
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = '', #suffix to be added to the model type
    ):
    model_type = 'Ring-DeepESN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']


    
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        num_units = Nh_model_selection # the number of units in the reservoir for the model selection phase

        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling']
        inter_scaling_values = hyperparameters_model_selection['inter_scaling']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling']

        # --- model selection start ---
        best_val_score = 0

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            inter_scaling = inter_scaling_values[np.random.randint(low = 0, high=len(inter_scaling_values))]
            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms):
                model = RingDeepESN_readoutCV(num_units, 
                        num_layers = num_layers,
                        leaky = leaky,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        spectral_radius= spectral_radius, 
                        inter_scaling = inter_scaling,
                        cv = None)

                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):
                best_leaky = leaky
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_inter_scaling = inter_scaling
                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}'.
                      format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling))
                if val_score == 1.0:
                    break #early stopping if perfect score is achieved
            #else:
            #    print('{} - Score = {}'.format(i,val_score)) #print the score of the current configuration
        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling), f)
        print('Selected hyper-parameters:')
        print('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}'
              .format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}\n'.
                             format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling))

        #now set the hyper-parameters for the test phase
        leaky = best_leaky
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        inter_scaling = best_inter_scaling
        
    
    if hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        leaky = hyperparameters_test['leaky']
        input_scaling = hyperparameters_test['input_scaling']
        bias_scaling = hyperparameters_test['bias_scaling']
        spectral_radius = hyperparameters_test['spectral_radius']
        inter_scaling = hyperparameters_test['inter_scaling']
        
    #otherwise use the hyper-parameters found during model selection
    
    print('Using the following hyper-parameters:')
    print('leaky = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}'.
          format(leaky, input_scaling, bias_scaling, spectral_radius, inter_scaling))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    output_ts = [] #output of the model on the test set
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        output_ts.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        

        for i in range(num_guesses):
            model = RingDeepESN_readoutCV(num_units, leaky = leaky,input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, inter_scaling = inter_scaling,
                            cv = None)
            initial_time_tr = time()
            
            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)
            #calculate the output of the model and required time
            initial_time_ts = time()
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)
            output_ts[-1].append(y_pred)
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()


def HFESN_experiment_classification(results_path, 
                     dataset, 
                     hyperparameters_model_selection=None, 
                     hyperparameters_test=None, 
                     Nh=[100], 
                     Nh_model_selection=100, 
                     max_trials=100,  
                     max_time=60*60*5, 
                     num_guesses_ms=1, 
                     num_guesses=5, 
                     suffix_model_type=''):
    model_type = 'HFESN' + suffix_model_type

    # Dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']


    model_selection_times_filename = os.path.join(results_path, 'model_selection_times_' + model_type + '.p')
    times_filename = os.path.join(results_path, 'times_' + model_type + '.p')
    accuracy_filename = os.path.join(results_path, 'accuracy_' + model_type + '.p')
    accuracy_val_filename = os.path.join(results_path,'accuracy_val_'+model_type+'.p')
    outputs_filename = os.path.join(results_path, 'outputs_' + model_type + '.p')
    selected_hyperparameters_filename = os.path.join(results_path, 'selected_hyperparameters_' + model_type + '.p')

    results_logger_filename = os.path.join(results_path, 'results_logger_' + model_type + '.txt')

    results_logger = open(results_logger_filename, 'w')
    results_logger.write('Experiment with ' + model_type + ' on dataset ' + dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = ' + time_string_start + '\n')

    if hyperparameters_model_selection is not None:
        # Model selection
        num_units = Nh_model_selection

        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling_hf']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling_hf']

        best_val_score = 0
        print('Model selection started')
        initial_model_selection_time = time()

        for i in range(max_trials):
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))

            if (time() - initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            leaky = leaky_values[np.random.randint(low=0, high=len(leaky_values))]
            spectral_radius = spectral_radius_values[np.random.randint(low=0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low=0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low=0, high=len(bias_scaling_values))]

            val_score = 0
            for _ in range(num_guesses_ms):
                model = HFESN_readoutCV(num_units, 
                                        input_scaling=input_scaling, 
                                        bias_scaling=bias_scaling, 
                                        spectral_radius=spectral_radius, 
                                        leaky=leaky,
                                        cv=None)
                model.fit(x_train, y_train)
                val_score += model.evaluate(x_val, y_val)
            val_score /= num_guesses_ms

            if val_score > best_val_score:
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_val_score = val_score
                best_leaky = leaky   
                print('{} - Best Score = {}'.format(i, best_val_score))
                print('----- num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; leaky = {}'.format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, leaky))
                if val_score == 1.0:
                    break
            
        print('Model selection completed')
        elapsed_model_selection_time = time() - initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = ' + time_string + '\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time / 60))

        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky,num_units, best_input_scaling, best_bias_scaling, best_spectral_radius), f)
        
        with open(accuracy_val_filename, 'wb') as f:
            pickle.dump(best_val_score, f)

        print('Selected hyper-parameters:')
        print('num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; leaky = {}'.format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_leaky))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; leaky = {}\n'.format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_leaky))

        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        leaky = best_leaky

    elif hyperparameters_test is not None:
        input_scaling = hyperparameters_test['input_scaling_hf']
        bias_scaling = hyperparameters_test['bias_scaling_hf']
        spectral_radius = hyperparameters_test['spectral_radius']
        leaky = hyperparameters_test['leaky']
    
    else:
        print(f"--> Caricamento parametri dal precedente step: {selected_hyperparameters_filename}")
        if os.path.exists(selected_hyperparameters_filename):
            with open(selected_hyperparameters_filename, 'rb') as f:
                best_leaky, ms_num_units, best_input_scaling, best_bias_scaling, best_spectral_radius = pickle.load(f)
            
            leaky = best_leaky
            input_scaling = best_input_scaling
            bias_scaling = best_bias_scaling
            spectral_radius = best_spectral_radius
        else:
            raise FileNotFoundError(f"ERRORE: File {selected_hyperparameters_filename} non trovato. Fare prima la Model Selection!")
        
        if os.path.exists(accuracy_val_filename):
                with open(accuracy_val_filename, 'rb') as f:
                    best_val_score = pickle.load(f)
                print(f"--> Validation Accuracy caricata: {best_val_score}")
        else:
                best_val_score = "N/A (File val_score non trovato)"

    print('Using the following hyper-parameters:')
    print('input_scaling = {}; bias_scaling = {}; spectral_radius = {}; leaky = {}'.format(input_scaling, bias_scaling, spectral_radius, leaky))

    acc_ts = [] #accuracy achieved on the test set
    acc_tr = []
    output_ts = [] #output of the model on the test set
    output_tr = []
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:

        #instantiate acc_ts for this number of units
        acc_ts.append([])
        acc_tr.append([])
        output_ts.append([])
        output_tr.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        energy_tr_list = []
        co2_tr_list = []
        energy_ts_list = []
        co2_ts_list = []
        
        for i in range(num_guesses):
            model = HFESN_readoutCV(num_units, 
                                    input_scaling=input_scaling, 
                                    bias_scaling=bias_scaling, 
                                    spectral_radius=spectral_radius, 
                                    leaky=leaky,
                                    cv=None)
            tracker_tr = EmissionsTracker(project_name=f"HFESN_Train_guess_{i}", log_level="error",save_to_file=False)
            tracker_tr.start()
            initial_time_tr = time()

            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            tracker_tr.stop()
            energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
            co2_tr_list.append(tracker_tr.final_emissions_data.emissions)

            y_pred_train = model.compute_output(x_train_all)
            acc_train = model.evaluate(x_train_all, y_train_all)
            
            output_tr[-1].append(y_pred_train)
            acc_tr[-1].append(acc_train)
            
            ##inizializzo tracker test          
            tracker_ts = EmissionsTracker(project_name=f"HFESN_Test_guess_{i}", log_level="error",save_to_file=False)
            tracker_ts.start()
            initial_time_ts = time()
            
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)

            tracker_ts.stop()
            energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
            co2_ts_list.append(tracker_ts.final_emissions_data.emissions)

            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- Accurancy (VAL): {}'.format(best_val_score))
        print('----- Accuracy (TR): MEAN {} STD {}'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- Accurancy (VAL): {}\n'.format(best_val_score))
        results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
   
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = ' + time_string_end + '\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f)

    print('Results:')
    print('Start time: ' + time_string_start)
    print('End time: ' + time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time / 60))
    print('Accuracies on TS: {}'.format(acc_ts))
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]), np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]), np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]), np.std(required_ts_time[i])))

    results_logger.write('** Results:\n')
    results_logger.write('Start time: ' + time_string_start + '\n')
    results_logger.write('End time: ' + time_string_end + '\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time / 60))
    results_logger.close()

def HFESN_ideal_experiment_classification(results_path, 
                     dataset, 
                     hyperparameters_model_selection=None, 
                     hyperparameters_test=None, 
                     Nh=[100], 
                     Nh_model_selection=100, 
                     max_trials=100,  
                     max_time=60*60*5, 
                     num_guesses_ms=1, 
                     num_guesses=5, 
                     suffix_model_type=''):
    model_type = 'HFESN_ideal' + suffix_model_type

    # Dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    model_selection_times_filename = os.path.join(results_path, 'model_selection_times_' + model_type + '.p')
    times_filename = os.path.join(results_path, 'times_' + model_type + '.p')
    accuracy_filename = os.path.join(results_path, 'accuracy_' + model_type + '.p')
    outputs_filename = os.path.join(results_path, 'outputs_' + model_type + '.p')
    selected_hyperparameters_filename = os.path.join(results_path, 'selected_hyperparameters_' + model_type + '.p')

    results_logger_filename = os.path.join(results_path, 'results_logger_' + model_type + '.txt')

    results_logger = open(results_logger_filename, 'w')
    results_logger.write('Experiment with ' + model_type + ' on dataset ' + dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = ' + time_string_start + '\n')

    if hyperparameters_model_selection is not None:
        # Model selection
        num_units = Nh_model_selection

        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling_hf']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling_hf']


        best_val_score = 0
        print('Model selection started')
        initial_model_selection_time = time()

        for i in range(max_trials):
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))

            if (time() - initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            leaky = leaky_values[np.random.randint(low=0, high=len(leaky_values))]
            spectral_radius = spectral_radius_values[np.random.randint(low=0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low=0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low=0, high=len(bias_scaling_values))]

            val_score = 0
            for _ in range(num_guesses_ms):
                model = HFESN_readoutCV_ideal(num_units, 
                                        input_scaling=input_scaling, 
                                        bias_scaling=bias_scaling, 
                                        spectral_radius=spectral_radius, 
                                        leaky=leaky,
                                        cv=None)
                model.fit(x_train, y_train)
                val_score += model.evaluate(x_val, y_val)
            val_score /= num_guesses_ms

            if val_score > best_val_score:
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_val_score = val_score
                best_leaky = leaky
                print('{} - Best Score = {}'.format(i, best_val_score))
                print('----- num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; leaky = {}'.format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_leaky))
                if val_score == 1.0:
                    break


        print('Model selection completed')
        elapsed_model_selection_time = time() - initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = ' + time_string + '\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time / 60))

        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_leaky), f)
        print('Selected hyper-parameters:')
        print('num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; leaky = {}'.format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_leaky))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; leaky = {}\n'.format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_leaky))

        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        leaky = best_leaky

    if hyperparameters_test is not None:
        input_scaling = hyperparameters_test['input_scaling_hf']
        bias_scaling = hyperparameters_test['bias_scaling_hf']
        spectral_radius = hyperparameters_test['spectral_radius']
        leaky = hyperparameters_test['leaky']

    print('Using the following hyper-parameters:')
    print('input_scaling = {}; bias_scaling = {}; spectral_radius = {}; leaky = {}'.format(input_scaling, bias_scaling, spectral_radius, leaky))

    acc_ts = []
    output_ts = []
    required_tr_time = []
    required_ts_time = []

    for num_units in Nh:
        acc_ts.append([])
        output_ts.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        
        for i in range(num_guesses):
            model = HFESN_readoutCV_ideal(num_units, 
                                    input_scaling=input_scaling, 
                                    bias_scaling=bias_scaling, 
                                    spectral_radius=spectral_radius, 
                                    leaky=leaky,
                                    cv=None)
            initial_time_tr = time()
            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time() - initial_time_tr)

            initial_time_ts = time()
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time() - initial_time_ts)
            output_ts[-1].append(y_pred)

            acc = model.evaluate(x_test, y_test)
            print('Result for guess {} = {}'.format(i, acc))
            acc_ts[-1].append(acc)

        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]), np.std(acc_ts[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]), np.std(required_tr_time[-1])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]), np.std(required_ts_time[-1])))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]), np.std(acc_ts[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]), np.std(required_tr_time[-1])))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]), np.std(required_ts_time[-1])))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))

    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = ' + time_string_end + '\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f)

    print('Results:')
    print('Start time: ' + time_string_start)
    print('End time: ' + time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time / 60))
    print('Accuracies on TS: {}'.format(acc_ts))
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]), np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]), np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]), np.std(required_ts_time[i])))

    results_logger.write('** Results:\n')
    results_logger.write('Start time: ' + time_string_start + '\n')
    results_logger.write('End time: ' + time_string_end + '\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time / 60))
    results_logger.close()


def HFDeepESN_experiment_classification(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   num_layers = 2, #number of layers in the deep ESN
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = '' #suffix to be added to the model type
    ):
    model_type = 'HFDeepESN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    accuracy_val_filename = os.path.join(results_path,'accuracy_val_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        num_units = Nh_model_selection # the number of units in the reservoir for the model selection phase

        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling_hf']
        inter_scaling_values = hyperparameters_model_selection['inter_scaling_hf']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling_hf']
        leaky_values = hyperparameters_model_selection['leaky']

        # --- model selection start ---
        best_val_score = 0

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            inter_scaling = inter_scaling_values[np.random.randint(low = 0, high=len(inter_scaling_values))]
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms):
                model = HFDeepESN_readoutCV(num_units, 
                        num_layers = num_layers,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        spectral_radius= spectral_radius, 
                        leaky= leaky,
                        inter_scaling = inter_scaling,
                        cv = None)
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)

            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_inter_scaling = inter_scaling
                best_leaky = leaky
                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('-----  num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}; leaky = {}'.
                      format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling, best_leaky))
                if val_score == 1.0:
                    break #early stopping if perfect score is achieved

        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky,num_units, best_input_scaling, best_bias_scaling, best_spectral_radius,best_inter_scaling), f)
        
        with open(accuracy_val_filename, 'wb') as f:
            pickle.dump(best_val_score, f)

        print('Selected hyper-parameters:')
        print('num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}; leaky = {}'
              .format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling, best_leaky))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}; leaky = {}\n'.
                             format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling, best_leaky))

        #now set the hyper-parameters for the test phase
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        inter_scaling = best_inter_scaling
        leaky = best_leaky
        
    
    elif hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        input_scaling = hyperparameters_test['input_scaling_hf']
        bias_scaling = hyperparameters_test['bias_scaling_hf']
        spectral_radius = hyperparameters_test['spectral_radius']
        inter_scaling = hyperparameters_test['inter_scaling_hf']
        leaky = hyperparameters_test['leaky']
    
    else:
        print(f"--> Caricamento parametri dal precedente step: {selected_hyperparameters_filename}")
        if os.path.exists(selected_hyperparameters_filename):
            with open(selected_hyperparameters_filename, 'rb') as f:
                best_leaky, ms_num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling = pickle.load(f)
            
            leaky = best_leaky
            input_scaling = best_input_scaling
            bias_scaling = best_bias_scaling
            spectral_radius = best_spectral_radius
            inter_scaling = best_inter_scaling
        else:
            raise FileNotFoundError(f"ERRORE: File {selected_hyperparameters_filename} non trovato. Fare prima la Model Selection!")
        
        if os.path.exists(accuracy_val_filename):
                with open(accuracy_val_filename, 'rb') as f:
                    best_val_score = pickle.load(f)
                print(f"--> Validation Accuracy caricata: {best_val_score}")
        else:
                best_val_score = "N/A (File val_score non trovato)"


        
    #otherwise use the hyper-parameters found during model selection
    
    print('Using the following hyper-parameters:')
    print('input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}; leaky = {}'.
          format(input_scaling, bias_scaling, spectral_radius, inter_scaling, leaky))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    acc_tr = []
    output_ts = [] #output of the model on the test set
    output_tr = []
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        acc_tr.append([])
        output_ts.append([])
        output_tr.append([])
        required_tr_time.append([])
        required_ts_time.append([])
        
        print('Testing the model with {} units'.format(num_units))

        energy_tr_list = []
        co2_tr_list = []
        energy_ts_list = []
        co2_ts_list = []

        for i in range(num_guesses):
            model = HFDeepESN_readoutCV(num_units, 
                            num_layers = num_layers,
                            input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, inter_scaling = inter_scaling,
                            leaky = leaky,
                            cv = None)
            #inizializzo tracker traning
            tracker_tr = EmissionsTracker(project_name=f"HFDeepESN_Train_guess_{i}", log_level="error",save_to_file=False)
            tracker_tr.start()
            initial_time_tr = time()

            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            tracker_tr.stop()
            energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
            co2_tr_list.append(tracker_tr.final_emissions_data.emissions)

            y_pred_train = model.compute_output(x_train_all)
            acc_train = model.evaluate(x_train_all, y_train_all)
            
            output_tr[-1].append(y_pred_train)
            acc_tr[-1].append(acc_train)
            
            ##inizializzo tracker test          
            tracker_ts = EmissionsTracker(project_name=f"HFDeepESN_Test_guess_{i}", log_level="error",save_to_file=False)
            tracker_ts.start()
            initial_time_ts = time()
            
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)

            tracker_ts.stop()
            energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
            co2_ts_list.append(tracker_ts.final_emissions_data.emissions)

            output_ts[-1].append(y_pred)
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)

        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- Accurancy (VAL): {}'.format(best_val_score))
        print('----- Accuracy (TR): MEAN {} STD {}'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #print('trainable parameters = {}'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- Accurancy (VAL): {}\n'.format(best_val_score))
        results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()


def HFDeepESN_ideal_experiment_classification(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   num_layers = 2, #number of layers in the deep ESN
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = '' #suffix to be added to the model type
    ):
    model_type = 'HFDeepESN_ideal'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        num_units = Nh_model_selection # the number of units in the reservoir for the model selection phase

        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling_hf']
        inter_scaling_values = hyperparameters_model_selection['inter_scaling_hf']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling_hf']
        leaky_values = hyperparameters_model_selection['leaky']
        # --- model selection start ---
        best_val_score = 0

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            inter_scaling = inter_scaling_values[np.random.randint(low = 0, high=len(inter_scaling_values))]
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]
            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms):
                model = HFDeepESN_readoutCV_ideal(num_units, 
                        num_layers = num_layers,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        spectral_radius= spectral_radius, 
                        inter_scaling = inter_scaling,
                        leaky = leaky,
                        cv = None)
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_inter_scaling = inter_scaling
                best_leaky = leaky
                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('-----  num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}; leaky = {}'.
                      format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling, best_leaky))
                if val_score == 1.0:
                    break #early stopping if perfect score is achieved
            #else:
            #    print('{} - Score = {}'.format(i,val_score)) #print the score of the current configuration
        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((num_units, best_input_scaling, best_bias_scaling, best_spectral_radius ), f)
        print('Selected hyper-parameters:')
        print('num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}; leaky = {}'
              .format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling, best_leaky))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}; leaky = {}\n'.
                             format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_inter_scaling, best_leaky))

        #now set the hyper-parameters for the test phase
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        inter_scaling = best_inter_scaling
        leaky = best_leaky
        
    
    if hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        input_scaling = hyperparameters_test['input_scaling_hf']
        bias_scaling = hyperparameters_test['bias_scaling_hf']
        spectral_radius = hyperparameters_test['spectral_radius']
        inter_scaling = hyperparameters_test['inter_scaling_hf']
        leaky = hyperparameters_test['leaky']
        
    #otherwise use the hyper-parameters found during model selection
    
    print('Using the following hyper-parameters:')
    print('input_scaling = {}; bias_scaling = {}; spectral_radius = {}; inter_scaling = {}'.
          format(input_scaling, bias_scaling, spectral_radius, inter_scaling))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    output_ts = [] #output of the model on the test set
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        output_ts.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        

        print('Testing the model with {} units'.format(num_units))

        for i in range(num_guesses):
            model = HFDeepESN_readoutCV_ideal(num_units, 
                            num_layers = num_layers,
                            input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, inter_scaling = inter_scaling,
                            leaky = leaky,
                            cv = None)
            initial_time_tr = time()
            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            #calculate the output of the model and required time
            initial_time_ts = time()
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)
            output_ts[-1].append(y_pred)
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()


#### for comparison with state of the art ####
def MF_ESN_experiment_classification(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = '', #suffix to be added to the model type
    ):
    model_type = 'MF_ESN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selection
        #hyper-parameters to tune:

        num_units = Nh_model_selection # the number of units in the non-linear reservoir for the model selection phase

        
        memory_factor_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling']
        p_values = hyperparameters_model_selection['p']
        dt_values = hyperparameters_model_selection['dt']
        gamma_values = hyperparameters_model_selection['gamma'] #do not mislead gamma with the gamma of the euler state network


        # --- model selection start ---
        best_val_score = 0

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            
            memory_factor =  memory_factor_values[np.random.randint(low = 0, high=len(memory_factor_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            p = p_values[np.random.randint(low = 0, high=len(p_values))]
            dt = dt_values[np.random.randint(low = 0, high=len(dt_values))]
            gamma = gamma_values[np.random.randint(low = 0, high=len(gamma_values))]
            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms):
                model = MFcv(num_units, 
                        memory_factor = memory_factor,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        p = p,
                        dt = dt,
                        gamma = gamma,
                        cv = None)
                
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_memory_factor = memory_factor
                best_p = p
                best_dt = dt
                best_gamma = gamma
                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- num_units = {}; input_scaling = {}; bias_scaling = {}; memory_factor = {}; p = {}; dt = {}; gamma = {}'.
                      format(num_units, best_input_scaling, best_bias_scaling, best_memory_factor, best_p, best_dt, best_gamma))
                if val_score == 1.0:
                    break #early stopping if perfect score is achieved

        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((num_units, best_input_scaling, best_bias_scaling, best_memory_factor, best_p, best_dt, best_gamma), f)
        print('Selected hyper-parameters:')
        print('num_units = {}; input_scaling = {}; bias_scaling = {}; memory_factor = {}; p = {}; dt = {}; gamma = {}'
              .format(num_units, best_input_scaling, best_bias_scaling, best_memory_factor, best_p, best_dt, best_gamma))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('num_units = {}; input_scaling = {}; bias_scaling = {}; best_memory_factor = {}; p = {}; dt = {}; gamma = {}\n'.
                             format(num_units, best_input_scaling, best_bias_scaling, best_memory_factor, best_p, best_dt, best_gamma))

        #now set the hyper-parameters for the test phase
        
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        memory_factor = best_memory_factor
        p = best_p
        dt = best_dt
        gamma = best_gamma

        
    
    if hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        input_scaling = hyperparameters_test['input_scaling']
        bias_scaling = hyperparameters_test['bias_scaling']
        memory_factor = hyperparameters_test['memory_factor']
        p = hyperparameters_test['p']
        dt = hyperparameters_test['dt']
        gamma = hyperparameters_test['gamma']


        
    #otherwise use the hyper-parameters found during model selection
    
    print('Using the following hyper-parameters:')
    print('input_scaling = {}; bias_scaling = {}; memory_factor = {}; p = {}; dt = {}; gamma = {}'.
          format(input_scaling, bias_scaling, memory_factor, p, dt, gamma))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    output_ts = [] #output of the model on the test set
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        output_ts.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        for i in range(num_guesses):
            model = MFcv(num_units, input_scaling = input_scaling,
                            bias_scaling = bias_scaling,memory_factor = memory_factor, p = p,
                            dt = dt, gamma = gamma, 
                            cv = None)
            initial_time_tr = time()
            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)
            #required_tr_time.append(time()-initial_time_tr)
            #calculate the output of the model and required time
            initial_time_ts = time()
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)
            #required_ts_time.append(time()-initial_time_ts)
            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()

def ResESN_experiment_classification(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = '', #suffix to be added to the model type
    ):
    model_type = 'ResESN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        num_units = Nh_model_selection # the number of units in the non-linear reservoir for the model selection phase

        
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling']
        alpha_values = hyperparameters_model_selection['alpha']
        beta_values = hyperparameters_model_selection['beta']


        # --- model selection start ---
        best_val_score = 0

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            alpha = alpha_values[np.random.randint(low = 0, high=len(alpha_values))]
            beta = beta_values[np.random.randint(low = 0, high=len(beta_values))]
            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms):
                model = ResESN(num_units, 
                        spectral_radius = spectral_radius,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        alpha = alpha,
                        beta = beta,
                        cv = None)
                
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_alpha = alpha
                best_beta = beta
                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; alpha = {}; beta = {}'.
                      format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_alpha, best_beta))
                if val_score == 1.0:
                    break #early stopping if perfect score is achieved

        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_alpha, best_beta), f)
        print('Selected hyper-parameters:')
        print('num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; alpha = {}; beta = {}'
              .format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_alpha, best_beta))
        #'spectral_radius = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('num_units = {}; input_scaling = {}; bias_scaling = {}; best_spectral_radius = {}; alpha = {}; beta = {}\n'.
                                format(num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_alpha, best_beta))
        

        #now set the hyper-parameters for the test phase
        
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        alpha = best_alpha
        beta = best_beta

        
    
    if hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        input_scaling = hyperparameters_test['input_scaling']
        bias_scaling = hyperparameters_test['bias_scaling']
        spectral_radius = hyperparameters_test['spectral_radius']
        alpha = hyperparameters_test['alpha']
        beta = hyperparameters_test['beta']



        
    #otherwise use the hyper-parameters found during model selection
    
    print('Using the following hyper-parameters:')
    print('input_scaling = {}; bias_scaling = {}; spectral_radius = {}; alpha = {}; beta = {}'.
          format(input_scaling, bias_scaling, spectral_radius, alpha, beta))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    output_ts = [] #output of the model on the test set
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        output_ts.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        for i in range(num_guesses):
            model = ResESN(num_units, input_scaling = input_scaling,
                            bias_scaling = bias_scaling,
                            spectral_radius = spectral_radius, alpha = alpha,
                            beta = beta, cv = None)
            initial_time_tr = time()
            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)
            #calculate the output of the model and required time
            initial_time_ts = time()
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)
            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()

def EuSN_experiment_classification(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = '', #suffix to be added to the model type
    ):
    model_type = 'EuSN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']
    

    
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    accuracy_val_filename = os.path.join(results_path,'accuracy_val_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        num_units = Nh_model_selection # the number of units in the non-linear reservoir for the model selection phase

        
        recurrent_scaling_values = hyperparameters_model_selection['recurrent_scaling']
        input_scaling_values = hyperparameters_model_selection['input_scaling']
        bias_scaling_values = hyperparameters_model_selection['bias_scaling']
        epsilon_values = hyperparameters_model_selection['epsilon']
        gamma_values = hyperparameters_model_selection['gamma_eu'] #this is the gamma for the euler state network


        # --- model selection start ---
        best_val_score = 0

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            
            recurrent_scaling = recurrent_scaling_values[np.random.randint(low = 0, high=len(recurrent_scaling_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            epsilon = epsilon_values[np.random.randint(low = 0, high=len(epsilon_values))]
            gamma = gamma_values[np.random.randint(low = 0, high=len(gamma_values))]

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms):
                model = EuSN_readoutCV(num_units, 
                        recurrent_scaling = recurrent_scaling,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        epsilon = epsilon,
                        gamma = gamma,
                        cv = None)
                
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_recurrent_scaling = recurrent_scaling
                best_epsilon = epsilon
                best_gamma = gamma
                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- num_units = {}; input_scaling = {}; bias_scaling = {}; recurrent_scaling = {}; epsilon = {}; gamma = {}'.
                      format(num_units, best_input_scaling, best_bias_scaling, best_recurrent_scaling, best_epsilon, best_gamma))   
                if val_score == 1.0:
                    break #early stopping if perfect score is achieved

        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((num_units, best_input_scaling, best_bias_scaling, best_recurrent_scaling, best_epsilon, best_gamma), f)
        
        with open(accuracy_val_filename, 'wb') as f:
            pickle.dump(best_val_score, f)

        print('Selected hyper-parameters:')
        print('num_units = {}; input_scaling = {}; bias_scaling = {}; recurrent_scaling = {}; epsilon = {}; gamma = {}'
              .format(num_units, best_input_scaling, best_bias_scaling, best_recurrent_scaling, best_epsilon, best_gamma))
        #'spectral_radius = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('num_units = {}; input_scaling = {}; bias_scaling = {}; recurrent_scaling = {}; epsilon = {}; gamma = {}\n'.
                                format(num_units, best_input_scaling, best_bias_scaling, best_recurrent_scaling, best_epsilon, best_gamma))
        

        #now set the hyper-parameters for the test phase
        
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        recurrent_scaling = best_recurrent_scaling
        epsilon = best_epsilon
        gamma = best_gamma


        
    
    elif hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        input_scaling = hyperparameters_test['input_scaling']
        bias_scaling = hyperparameters_test['bias_scaling']
        recurrent_scaling = hyperparameters_test['recurrent_scaling']
        epsilon = hyperparameters_test['epsilon']
        gamma = hyperparameters_test['gamma_eu']
    
    else:
        
        print(f"--> Caricamento parametri dal precedente step: {selected_hyperparameters_filename}")
        if os.path.exists(selected_hyperparameters_filename):

            with open(selected_hyperparameters_filename, 'rb') as f:                
                ms_num_units, best_input_scaling, best_bias_scaling, best_recurrent_scaling, best_epsilon, best_gamma = pickle.load(f)
            
            input_scaling = best_input_scaling
            bias_scaling = best_bias_scaling
            recurrent_scaling = best_recurrent_scaling
            epsilon = best_epsilon
            gamma = best_gamma
        else:
            raise FileNotFoundError(f"ERRORE: File {selected_hyperparameters_filename} non trovato. Fare prima la Model Selection!")
        
        if os.path.exists(accuracy_val_filename):
                with open(accuracy_val_filename, 'rb') as f:
                    best_val_score = pickle.load(f)
                print(f"--> Validation Accuracy caricata: {best_val_score}")
        else:
                best_val_score = "N/A (File val_score non trovato)"

        
    #otherwise use the hyper-parameters found during model selection
    
    print('Using the following hyper-parameters:')
    print('input_scaling = {}; bias_scaling = {}; recurrent_scaling = {}; epsilon = {}; gamma = {}'.
          format(input_scaling, bias_scaling, recurrent_scaling, epsilon, gamma))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    acc_tr = []
    output_ts = [] #output of the model on the test set
    output_tr = []
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        acc_tr.append([])
        output_ts.append([])
        output_tr.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))

        energy_tr_list = []
        co2_tr_list = []
        energy_ts_list = []
        co2_ts_list = []

        for i in range(num_guesses):
            model = EuSN_readoutCV(num_units, input_scaling = input_scaling,
                            bias_scaling = bias_scaling,
                            recurrent_scaling = recurrent_scaling, epsilon = epsilon,
                            gamma = gamma,
                            cv = None)
            tracker_tr = EmissionsTracker(project_name=f"EuSN_Train_guess_{i}", log_level="error",save_to_file=False)
            tracker_tr.start()
            initial_time_tr = time()

            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            tracker_tr.stop()
            energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
            co2_tr_list.append(tracker_tr.final_emissions_data.emissions)

            y_pred_train = model.compute_output(x_train_all)
            acc_train = model.evaluate(x_train_all, y_train_all)
            
            output_tr[-1].append(y_pred_train)
            acc_tr[-1].append(acc_train)
            
            ##inizializzo tracker test          
            tracker_ts = EmissionsTracker(project_name=f"EuSN_Test_guess_{i}", log_level="error",save_to_file=False)
            tracker_ts.start()
            initial_time_ts = time()
            
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)

            tracker_ts.stop()
            energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
            co2_ts_list.append(tracker_ts.final_emissions_data.emissions)

            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- Accurancy (VAL): {}'.format(best_val_score))
        print('----- Accuracy (TR): MEAN {} STD {}'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- Accurancy (VAL): {}\n'.format(best_val_score))
        results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
      
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()



## RMN experiments 

def RMN_experiment_classification(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = '', #suffix to be added to the model type
                ):
    model_type = 'RMN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    # there is a set of files used to store the results
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    accuracy_val_filename = os.path.join(results_path,'accuracy_val_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        # num_units is fixed
        num_units = Nh_model_selection # the number of units in the non-linear reservoir for the model selection phase

        #the following are explored
        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        input_scaling_values = hyperparameters_model_selection['input_scaling_2'] #this can also be 0
        bias_scaling_values = hyperparameters_model_selection['bias_scaling']
        memory_scaling_values = hyperparameters_model_selection['memory_scaling']
        # for the memory cell --
        memory_units_values = hyperparameters_model_selection['memory_units']
        input_scaling_m_values = hyperparameters_model_selection['input_scaling_m']

        # --- model selection start ---
        best_val_score = 0 # for classification, higher is better

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            # for the non-linear cell --
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            memory_scaling = memory_scaling_values[np.random.randint(low = 0, high=len(memory_scaling_values))]
            # for the memory cell --
            memory_units = memory_units_values[np.random.randint(low = 0, high=len(memory_units_values))]
            input_scaling_m = input_scaling_m_values[np.random.randint(low = 0, high=len(input_scaling_m_values))]

            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms): # num_guesses_ms times to average out randomness (on each reservoir instantiation with the same configuration)
                model = RMN_readoutCV(num_units, 
                        leaky = leaky,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        spectral_radius= spectral_radius, 
                        memory_scaling = memory_scaling,
                        input_scaling_m = input_scaling_m,
                        units_m= memory_units,
                        cv = None)
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):

                best_leaky = leaky
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_memory_scaling = memory_scaling
                best_memory_units = memory_units
                best_input_scaling_m = input_scaling_m

                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
                if val_score == 1.0:
                    break #early stopping if perfect accuracy is achieved
            
        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m), f)
        with open(accuracy_val_filename, 'wb') as f:
            pickle.dump(best_val_score, f)

        print('Selected hyper-parameters:')
        print('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}\n'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))

        #now set the hyper-parameters for the test phase
        leaky = best_leaky
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        memory_scaling = best_memory_scaling
        memory_units = best_memory_units
        input_scaling_m = best_input_scaling_m
        
        
    
    elif hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        leaky = hyperparameters_test['leaky']
        input_scaling = hyperparameters_test['input_scaling']
        bias_scaling = hyperparameters_test['bias_scaling']
        spectral_radius = hyperparameters_test['spectral_radius']
        memory_scaling = hyperparameters_test['memory_scaling']
        memory_units = hyperparameters_test['memory_units']
        input_scaling_m = hyperparameters_test['input_scaling_m']
    

    else:
        print(f"--> Caricamento parametri dal precedente step: {selected_hyperparameters_filename}")
        if os.path.exists(selected_hyperparameters_filename):
            with open(selected_hyperparameters_filename, 'rb') as f:
                best_leaky, ms_num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m = pickle.load(f)
            
            leaky = best_leaky
            input_scaling = best_input_scaling
            bias_scaling = best_bias_scaling
            spectral_radius = best_spectral_radius
            memory_scaling = best_memory_scaling
            memory_units = best_memory_units
            input_scaling_m = best_input_scaling_m
        else:
            raise FileNotFoundError(f"ERRORE: File {selected_hyperparameters_filename} non trovato. Fare prima la Model Selection!")

        if os.path.exists(accuracy_val_filename):
                with open(accuracy_val_filename, 'rb') as f:
                    best_val_score = pickle.load(f)
                print(f"--> Validation Accuracy caricata: {best_val_score}")
        else:
                best_val_score = "N/A (File val_score non trovato)"
        

    #otherwise use the hyper-parameters found during model selection in a previous step
    
    print('Using the following hyper-parameters:')
    print('leaky = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(leaky, input_scaling, bias_scaling, spectral_radius, memory_scaling, memory_units, input_scaling_m))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    acc_tr = []
    output_ts = [] #output of the model on the test set
    output_tr = []
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        acc_tr.append([])
        output_ts.append([])
        output_tr.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        energy_tr_list = []
        co2_tr_list = []
        energy_ts_list = []
        co2_ts_list = []

        for i in range(num_guesses):
            model = RMN_readoutCV(num_units, leaky = leaky,input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, 
                            memory_scaling = memory_scaling, units_m= memory_units, input_scaling_m = input_scaling_m,
                            cv = None)
            tracker_tr = EmissionsTracker(project_name=f"RMN_Train_guess_{i}", log_level="error",save_to_file=False)
            tracker_tr.start()
            initial_time_tr = time()

            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            tracker_tr.stop()
            energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
            co2_tr_list.append(tracker_tr.final_emissions_data.emissions)

            y_pred_train = model.compute_output(x_train_all)
            acc_train = model.evaluate(x_train_all, y_train_all)
            
            output_tr[-1].append(y_pred_train)
            acc_tr[-1].append(acc_train)
            
            ##inizializzo tracker test          
            tracker_ts = EmissionsTracker(project_name=f"RMN_Test_guess_{i}", log_level="error",save_to_file=False)
            tracker_ts.start()
            initial_time_ts = time()
            
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)

            tracker_ts.stop()
            energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
            co2_ts_list.append(tracker_ts.final_emissions_data.emissions)

            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- Accurancy (VAL): {}'.format(best_val_score))
        print('----- Accuracy (TR): MEAN {} STD {}'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- Accurancy (VAL): {}\n'.format(best_val_score))
        results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()


### experiments with a super simple HF RMN (an elementary one) ###

def HFRMN_experiment_classification_dense(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = 'dense', #suffix to be added to the model type
                ):
    model_type = 'HFRMN'+suffix_model_type
    print(model_type)
    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    # there is a set of files used to store the results
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    accuracy_val_filename = os.path.join(results_path,'accuracy_val_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        # num_units is fixed
        num_units = Nh_model_selection # the number of units in the non-linear reservoir for the model selection phase

        #the following are explored
        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        # the hf modules are scaled differently, because the nonlinearity is different
        # and the input that enters should be amplified differently
        input_scaling_values = hyperparameters_model_selection['input_scaling_2_hf'] # scaling of the input to the HF module
        bias_scaling_values = hyperparameters_model_selection['bias_scaling_hf'] # scaling of the bias to the HF module
        memory_scaling_values = hyperparameters_model_selection['memory_scaling_hf'] # scaling of the memory component from the linear layer ot the HF module
        # for the memory cell --
        memory_units_values = hyperparameters_model_selection['memory_units']
        # here there is no need to scale the values like in the case of the non-linear module
        input_scaling_m_values = hyperparameters_model_selection['input_scaling_m']

        # --- model selection start ---
        best_val_score = 0 # for classification, higher is better

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            # for the non-linear cell --
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            memory_scaling = memory_scaling_values[np.random.randint(low = 0, high=len(memory_scaling_values))]
            # for the memory cell --
            memory_units = memory_units_values[np.random.randint(low = 0, high=len(memory_units_values))]
            input_scaling_m = input_scaling_m_values[np.random.randint(low = 0, high=len(input_scaling_m_values))]

            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms): # num_guesses_ms times to average out randomness (on each reservoir instantiation with the same configuration)
                model = HFRMN_readoutCV_dense(num_units, 
                        leaky = leaky,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        spectral_radius= spectral_radius, 
                        memory_scaling = memory_scaling,
                        input_scaling_m = input_scaling_m,
                        units_m= memory_units,
                        cv = None)
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):

                best_leaky = leaky
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_memory_scaling = memory_scaling
                best_memory_units = memory_units
                best_input_scaling_m = input_scaling_m

                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
                if val_score == 1.0:
                    break #early stopping if perfect accuracy is achieved
            # else: #this for debug :)
            #     print('{} - Score = {}'.format(i,val_score))
            #     print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(leaky, num_units, input_scaling, bias_scaling, spectral_radius, memory_scaling, memory_units, input_scaling_m))  

            
        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m), f)
       
        with open(accuracy_val_filename, 'wb') as f:
            pickle.dump(best_val_score, f)   
       
        print('Selected hyper-parameters:')
        print('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}\n'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))

        #now set the hyper-parameters for the test phase
        leaky = best_leaky
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        memory_scaling = best_memory_scaling
        memory_units = best_memory_units
        input_scaling_m = best_input_scaling_m
        
        
    
    elif hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        leaky = hyperparameters_test['leaky']
        input_scaling = hyperparameters_test['input_scaling_hf']
        bias_scaling = hyperparameters_test['bias_scaling_hf']
        spectral_radius = hyperparameters_test['spectral_radius']
        memory_scaling = hyperparameters_test['memory_scaling_hf']
        memory_units = hyperparameters_test['memory_units']
        input_scaling_m = hyperparameters_test['input_scaling_m']
    
    else:
        print(f"--> Caricamento parametri dal precedente step: {selected_hyperparameters_filename}")
        if os.path.exists(selected_hyperparameters_filename):
            with open(selected_hyperparameters_filename, 'rb') as f:
                best_leaky, ms_num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m = pickle.load(f)
            
            leaky = best_leaky
            input_scaling = best_input_scaling
            bias_scaling = best_bias_scaling
            spectral_radius = best_spectral_radius
            memory_scaling = best_memory_scaling
            memory_units = best_memory_units
            input_scaling_m = best_input_scaling_m
        else:
            raise FileNotFoundError(f"ERRORE: File {selected_hyperparameters_filename} non trovato. Fare prima la Model Selection!")

        if os.path.exists(accuracy_val_filename):
                with open(accuracy_val_filename, 'rb') as f:
                    best_val_score = pickle.load(f)
                print(f"--> Validation Accuracy caricata: {best_val_score}")
        else:
                best_val_score = "N/A (File val_score non trovato)"
        

    #otherwise use the hyper-parameters found during model selection in a previous step
    
    print('Using the following hyper-parameters:')
    print('leaky = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(leaky, input_scaling, bias_scaling, spectral_radius, memory_scaling, memory_units, input_scaling_m))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    acc_tr = []
    output_ts = [] #output of the model on the test set
    output_tr = []
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        acc_tr.append([])
        output_ts.append([])
        output_tr.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        energy_tr_list = []
        co2_tr_list = []
        energy_ts_list = []
        co2_ts_list = []

        for i in range(num_guesses):
            model = HFRMN_readoutCV_dense(num_units, leaky = leaky,input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, 
                            memory_scaling = memory_scaling, units_m= memory_units, input_scaling_m = input_scaling_m,
                            cv = None)
            tracker_tr = EmissionsTracker(project_name=f"HFRMN_dense_Train_guess_{i}", log_level="error",save_to_file=False)
            tracker_tr.start()
            initial_time_tr = time()

            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            tracker_tr.stop()
            energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
            co2_tr_list.append(tracker_tr.final_emissions_data.emissions)

            y_pred_train = model.compute_output(x_train_all)
            acc_train = model.evaluate(x_train_all, y_train_all)
            
            output_tr[-1].append(y_pred_train)
            acc_tr[-1].append(acc_train)
            
            ##inizializzo tracker test          
            tracker_ts = EmissionsTracker(project_name=f"HFRMN_dense_Test_guess_{i}", log_level="error",save_to_file=False)
            tracker_ts.start()
            initial_time_ts = time()
            
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)

            tracker_ts.stop()
            energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
            co2_ts_list.append(tracker_ts.final_emissions_data.emissions)

            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- Accurancy (VAL): {}'.format(best_val_score))
        print('----- Accuracy (TR): MEAN {} STD {}'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- Accurancy (VAL): {}\n'.format(best_val_score))
        results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()

def HFRMN_experiment_classification_dense_ideal(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = 'dense_ideal', #suffix to be added to the model type
                ):
    model_type = 'HFRMN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    # there is a set of files used to store the results
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    accuracy_val_filename = os.path.join(results_path,'accuracy_val_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        # num_units is fixed
        num_units = Nh_model_selection # the number of units in the non-linear reservoir for the model selection phase

        #the following are explored
        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        # the hf modules are scaled differently, because the nonlinearity is different
        # and the input that enters should be amplified differently
        input_scaling_values = hyperparameters_model_selection['input_scaling_2_hf'] # scaling of the input to the HF module
        bias_scaling_values = hyperparameters_model_selection['bias_scaling_hf'] # scaling of the bias to the HF module
        memory_scaling_values = hyperparameters_model_selection['memory_scaling_hf'] # scaling of the memory component from the linear layer ot the HF module
        # for the memory cell --
        memory_units_values = hyperparameters_model_selection['memory_units']
        # here there is no need to scale the values like in the case of the non-linear module
        input_scaling_m_values = hyperparameters_model_selection['input_scaling_m']

        # --- model selection start ---
        best_val_score = 0 # for classification, higher is better

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            # for the non-linear cell --
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            memory_scaling = memory_scaling_values[np.random.randint(low = 0, high=len(memory_scaling_values))]
            # for the memory cell --
            memory_units = memory_units_values[np.random.randint(low = 0, high=len(memory_units_values))]
            input_scaling_m = input_scaling_m_values[np.random.randint(low = 0, high=len(input_scaling_m_values))]

            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms): # num_guesses_ms times to average out randomness (on each reservoir instantiation with the same configuration)
                model = HFRMN_readoutCV_dense_ideal(num_units, 
                        leaky = leaky,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        spectral_radius= spectral_radius, 
                        memory_scaling = memory_scaling,
                        input_scaling_m = input_scaling_m,
                        units_m= memory_units,
                        cv = None)
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):

                best_leaky = leaky
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_memory_scaling = memory_scaling
                best_memory_units = memory_units
                best_input_scaling_m = input_scaling_m

                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
                if val_score == 1.0:
                    break #early stopping if perfect accuracy is achieved
            # else: #this for debug :)
            #     print('{} - Score = {}'.format(i,val_score))
            #     print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(leaky, num_units, input_scaling, bias_scaling, spectral_radius, memory_scaling, memory_units, input_scaling_m))  

            
        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m), f)

        with open(accuracy_val_filename, 'wb') as f:
            pickle.dump(best_val_score, f)

        print('Selected hyper-parameters:')
        print('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}\n'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))

        #now set the hyper-parameters for the test phase
        leaky = best_leaky
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        memory_scaling = best_memory_scaling
        memory_units = best_memory_units
        input_scaling_m = best_input_scaling_m
        
        
    
    elif hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        leaky = hyperparameters_test['leaky']
        input_scaling = hyperparameters_test['input_scaling_hf']
        bias_scaling = hyperparameters_test['bias_scaling_hf']
        spectral_radius = hyperparameters_test['spectral_radius']
        memory_scaling = hyperparameters_test['memory_scaling_hf']
        memory_units = hyperparameters_test['memory_units']
        input_scaling_m = hyperparameters_test['input_scaling_m']
    
    else:
        print(f"--> Caricamento parametri dal precedente step: {selected_hyperparameters_filename}")
        if os.path.exists(selected_hyperparameters_filename):
            with open(selected_hyperparameters_filename, 'rb') as f:
                best_leaky, ms_num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m = pickle.load(f)
            
            leaky = best_leaky
            input_scaling = best_input_scaling
            bias_scaling = best_bias_scaling
            spectral_radius = best_spectral_radius
            memory_scaling = best_memory_scaling
            memory_units = best_memory_units
            input_scaling_m = best_input_scaling_m
        else:
            raise FileNotFoundError(f"ERRORE: File {selected_hyperparameters_filename} non trovato. Fare prima la Model Selection!")
        
        if os.path.exists(accuracy_val_filename):
                with open(accuracy_val_filename, 'rb') as f:
                    best_val_score = pickle.load(f)
                print(f"--> Validation Accuracy caricata: {best_val_score}")
        else:
                best_val_score = "N/A (File val_score non trovato)"

        

    #otherwise use the hyper-parameters found during model selection in a previous step
    
    print('Using the following hyper-parameters:')
    print('leaky = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(leaky, input_scaling, bias_scaling, spectral_radius, memory_scaling, memory_units, input_scaling_m))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    acc_tr = []
    output_ts = [] #output of the model on the test set
    output_tr = []
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        acc_tr.append([])
        output_ts.append([])
        output_tr.append([])
        required_tr_time.append([])
        required_ts_time.append([])
        print('Testing the model with {} units'.format(num_units))
        
        energy_tr_list = []
        co2_tr_list = []
        energy_ts_list = []
        co2_ts_list = []


        for i in range(num_guesses):
            model = HFRMN_readoutCV_dense_ideal(num_units, leaky = leaky,input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, 
                            memory_scaling = memory_scaling, units_m= memory_units, input_scaling_m = input_scaling_m,
                            cv = None)
            tracker_tr = EmissionsTracker(project_name=f"HFRMN_dense_ideal_Train_guess_{i}", log_level="error",save_to_file=False)
            tracker_tr.start()
            initial_time_tr = time()

            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            tracker_tr.stop()
            energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
            co2_tr_list.append(tracker_tr.final_emissions_data.emissions)

            y_pred_train = model.compute_output(x_train_all)
            acc_train = model.evaluate(x_train_all, y_train_all)
            
            output_tr[-1].append(y_pred_train)
            acc_tr[-1].append(acc_train)
            
            ##inizializzo tracker test          
            tracker_ts = EmissionsTracker(project_name=f"HFRMN_dense_ideal_Test_guess_{i}", log_level="error",save_to_file=False)
            tracker_ts.start()
            initial_time_ts = time()
            
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)

            tracker_ts.stop()
            energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
            co2_ts_list.append(tracker_ts.final_emissions_data.emissions)

            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- Accurancy (VAL): {}'.format(best_val_score))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- Accurancy (VAL): {}\n'.format(best_val_score))
        results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()

def HFRMN_experiment_classification_sparse(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = 'sparse', #suffix to be added to the model type
                ):
    model_type = 'HFRMN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    # there is a set of files used to store the results
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    accuracy_val_filename = os.path.join(results_path,'accuracy_val_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        # num_units is fixed
        num_units = Nh_model_selection # the number of units in the non-linear reservoir for the model selection phase

        #the following are explored
        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        # the hf modules are scaled differently, because the nonlinearity is different
        # and the input that enters should be amplified differently
        input_scaling_values = hyperparameters_model_selection['input_scaling_2_hf'] # scaling of the input to the HF module
        bias_scaling_values = hyperparameters_model_selection['bias_scaling_hf'] # scaling of the bias to the HF module
        memory_scaling_values = hyperparameters_model_selection['memory_scaling_hf'] # scaling of the memory component from the linear layer ot the HF module
        # for the memory cell --
        memory_units_values = hyperparameters_model_selection['memory_units']
        # here there is no need to scale the values like in the case of the non-linear module
        input_scaling_m_values = hyperparameters_model_selection['input_scaling_m']

        # --- model selection start ---
        best_val_score = 0 # for classification, higher is better

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        
        #Crea un dizionario: {10: 0, 50: 0, 100: 0, 200: 0, 300: 0}
        #memory_units_total = memory_units_values
        #best_scores_per_memory = {m: 0 for m in memory_units_total}
        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            # for the non-linear cell --
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            memory_scaling = memory_scaling_values[np.random.randint(low = 0, high=len(memory_scaling_values))]
            # for the memory cell --
            memory_units = memory_units_values[np.random.randint(low = 0, high=len(memory_units_values))]
            
            input_scaling_m = input_scaling_m_values[np.random.randint(low = 0, high=len(input_scaling_m_values))]

            

        #perform the model selection
        #for memory_units in memory_units_total:
            #print(f"--- Sto testando con {memory_units} neuroni memoria ---")
            val_score = 0
            for _ in range(num_guesses_ms): # num_guesses_ms times to average out randomness (on each reservoir instantiation with the same configuration)
                    model = HFRMN_readoutCV_sparse(num_units, 
                            leaky = leaky,
                            input_scaling = input_scaling, 
                            bias_scaling = bias_scaling,
                            spectral_radius= spectral_radius, 
                            memory_scaling = memory_scaling,
                            input_scaling_m = input_scaling_m,
                            units_m= memory_units,
                            cv = None)
                    model.fit(x_train, y_train)
                    val_score = val_score + model.evaluate(x_val,y_val)
            
            val_score = val_score / num_guesses_ms
            # if (val_score > best_scores_per_memory[memory_units]):
            #    best_scores_per_memory[memory_units] = val_score
            #    print(f"   >>> Nuovo record per neuroni memoria {memory_units}: {val_score}")
            if (val_score > best_val_score):
            
                best_leaky = leaky
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_memory_scaling = memory_scaling
                best_memory_units = memory_units
                best_input_scaling_m = input_scaling_m

                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
                if val_score == 1.0:
                    break #early stopping if perfect accuracy is achieved
            # else: #this for debug :)
            #     print('{} - Score = {}'.format(i,val_score))
            #     print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(leaky, num_units, input_scaling, bias_scaling, spectral_radius, memory_scaling, memory_units, input_scaling_m))  

                    
        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m), f)
        
        with open(accuracy_val_filename, 'wb') as f:
            pickle.dump(best_val_score, f)

        print('Selected hyper-parameters:')
        print('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}\n'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))

        #now set the hyper-parameters for the test phase
        leaky = best_leaky
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        memory_scaling = best_memory_scaling
        memory_units = best_memory_units
        input_scaling_m = best_input_scaling_m
        

    
    elif hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        leaky = hyperparameters_test['leaky']
        input_scaling = hyperparameters_test['input_scaling_hf']
        bias_scaling = hyperparameters_test['bias_scaling_hf']
        spectral_radius = hyperparameters_test['spectral_radius']
        memory_scaling = hyperparameters_test['memory_scaling_hf']
        memory_units = hyperparameters_test['memory_units']
        input_scaling_m = hyperparameters_test['input_scaling_m']
    
    else:
        print(f"--> Caricamento parametri dal precedente step: {selected_hyperparameters_filename}")
        if os.path.exists(selected_hyperparameters_filename):
            with open(selected_hyperparameters_filename, 'rb') as f:
                best_leaky, ms_num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m = pickle.load(f)
            
            leaky = best_leaky
            input_scaling = best_input_scaling
            bias_scaling = best_bias_scaling
            spectral_radius = best_spectral_radius
            memory_scaling = best_memory_scaling
            memory_units = best_memory_units
            input_scaling_m = best_input_scaling_m
        else:
            raise FileNotFoundError(f"ERRORE: File {selected_hyperparameters_filename} non trovato. Fare prima la Model Selection!")
        
        if os.path.exists(accuracy_val_filename):
                with open(accuracy_val_filename, 'rb') as f:
                    best_val_score = pickle.load(f)
                print(f"--> Validation Accuracy caricata: {best_val_score}")
        else:
                best_val_score = "N/A (File val_score non trovato)"


        

    #otherwise use the hyper-parameters found during model selection in a previous step
    
    print('Using the following hyper-parameters:')
    print('leaky = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(leaky, input_scaling, bias_scaling, spectral_radius, memory_scaling, memory_units, input_scaling_m))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    acc_tr = []
    output_ts = [] #output of the model on the test set
    output_tr = []
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        acc_tr.append([])
        output_ts.append([])
        output_tr.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        energy_tr_list = []
        co2_tr_list = []
        energy_ts_list = []
        co2_ts_list = []

        for i in range(num_guesses):
            model = HFRMN_readoutCV_sparse(num_units, leaky = leaky,input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, 
                            memory_scaling = memory_scaling, units_m= memory_units, input_scaling_m = input_scaling_m,
                            cv = None)
            tracker_tr = EmissionsTracker(project_name=f"HFRMN_sparse_Train_guess_{i}", log_level="error",save_to_file=False)
            tracker_tr.start()
            initial_time_tr = time()

            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            tracker_tr.stop()
            energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
            co2_tr_list.append(tracker_tr.final_emissions_data.emissions)

            y_pred_train = model.compute_output(x_train_all)
            acc_train = model.evaluate(x_train_all, y_train_all)
            
            output_tr[-1].append(y_pred_train)
            acc_tr[-1].append(acc_train)
            
            ##inizializzo tracker test          
            tracker_ts = EmissionsTracker(project_name=f"HFRMN_sparse_Test_guess_{i}", log_level="error",save_to_file=False)
            tracker_ts.start()
            initial_time_ts = time()
            
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)

            tracker_ts.stop()
            energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
            co2_ts_list.append(tracker_ts.final_emissions_data.emissions)

            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- Accurancy (VAL): {}'.format(best_val_score))
        print('----- Accuracy (TR): MEAN {} STD {}'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- Accurancy (VAL): {}\n'.format(best_val_score))
        results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()

def HFRMN_experiment_classification_sparse_ideal(results_path, 
                   dataset, #the dataset to be used
                   hyperparameters_model_selection = None, #if not None, the hyperparameters to be explored during model selection are given
                   hyperparameters_test = None, #if not None, the hyperparameters to be used for the test phase are given
                   Nh = [100], #number of units in the reservoir for the test phase
                   Nh_model_selection = 100, #number of units in the reservoir for the model selection phase
                   max_trials = 100,  #number of configurations to be sampled (randomly) during model selection
                   max_time = 60*60*5, #maximum time allowed for model selection
                   num_guesses_ms = 1, #number of guesses needed for each configuration during model selection 
                   num_guesses = 5, #number of reservoir guesses for final evaluation after model selection
                   suffix_model_type = 'sparse_ideal', #suffix to be added to the model type
                ):
    model_type = 'HFRMN'+suffix_model_type

    #dataset organization
    x_train_all = dataset['x_train_all']
    y_train_all = dataset['y_train_all']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    x_val = dataset['x_val']
    y_val = dataset['y_val']
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    dataset_name = dataset['name']

    # there is a set of files used to store the results
    model_selection_times_filename = os.path.join(results_path,'model_selection_times_'+model_type+'.p')
    times_filename = os.path.join(results_path,'times_'+model_type+'.p')
    accuracy_filename = os.path.join(results_path,'accuracy_'+model_type+'.p')
    accuracy_val_filename = os.path.join(results_path,'accuracy_val_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    outputs_filename = os.path.join(results_path,'outputs_'+model_type+'.p')
    selected_hyperparameters_filename = os.path.join(results_path,'selected_hyperparameters_'+model_type+'.p')

    results_logger_filename = os.path.join(results_path,'results_logger_'+model_type+'.txt')

    results_logger = open(results_logger_filename,'w')
    results_logger.write('Experiment with '+model_type+' on dataset '+ dataset_name + ' starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = '+ time_string_start+'\n')


    if hyperparameters_model_selection is not None:
        #in this case it is necessary to perform model selectiom
        #hyper-parameters to tune:

        # num_units is fixed
        num_units = Nh_model_selection # the number of units in the non-linear reservoir for the model selection phase

        #the following are explored
        leaky_values = hyperparameters_model_selection['leaky']
        spectral_radius_values = hyperparameters_model_selection['spectral_radius']
        # the hf modules are scaled differently, because the nonlinearity is different
        # and the input that enters should be amplified differently
        input_scaling_values = hyperparameters_model_selection['input_scaling_2_hf'] # scaling of the input to the HF module
        bias_scaling_values = hyperparameters_model_selection['bias_scaling_hf'] # scaling of the bias to the HF module
        memory_scaling_values = hyperparameters_model_selection['memory_scaling_hf'] # scaling of the memory component from the linear layer ot the HF module
        # for the memory cell --
        memory_units_values = hyperparameters_model_selection['memory_units']
        # here there is no need to scale the values like in the case of the non-linear module
        input_scaling_m_values = hyperparameters_model_selection['input_scaling_m']

        # --- model selection start ---
        best_val_score = 0 # for classification, higher is better

        print('Model selection started')
            
        initial_model_selection_time = time() #start the timer for the model selection
        

        for i in range(max_trials):
    
            if (i % 100 == 0):
                print('* testing the {}-th {} configuration'.format(i, model_type))
            
            if (time()-initial_model_selection_time > max_time):
                print('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                results_logger.write('--> terminating the model selection for exceeding max time after {} configurations.\n'.format(i))
                break

            # hyper-parameters to tune:
            # for the non-linear cell --
            leaky = leaky_values[np.random.randint(low = 0, high=len(leaky_values))]
            spectral_radius =  spectral_radius_values[np.random.randint(low = 0, high=len(spectral_radius_values))]
            input_scaling = input_scaling_values[np.random.randint(low = 0, high=len(input_scaling_values))]
            bias_scaling = bias_scaling_values[np.random.randint(low = 0, high=len(bias_scaling_values))]
            memory_scaling = memory_scaling_values[np.random.randint(low = 0, high=len(memory_scaling_values))]
            # for the memory cell --
            memory_units = memory_units_values[np.random.randint(low = 0, high=len(memory_units_values))]
            input_scaling_m = input_scaling_m_values[np.random.randint(low = 0, high=len(input_scaling_m_values))]

            

            #perform the model selection
            val_score = 0
            for _ in range(num_guesses_ms): # num_guesses_ms times to average out randomness (on each reservoir instantiation with the same configuration)
                model = HFRMN_readoutCV_sparse_ideal(num_units, 
                        leaky = leaky,
                        input_scaling = input_scaling, 
                        bias_scaling = bias_scaling,
                        spectral_radius= spectral_radius, 
                        memory_scaling = memory_scaling,
                        input_scaling_m = input_scaling_m,
                        units_m= memory_units,
                        cv = None)
                model.fit(x_train, y_train)
                val_score = val_score + model.evaluate(x_val,y_val)
            
            val_score = val_score / num_guesses_ms

            if (val_score > best_val_score):

                best_leaky = leaky
                best_input_scaling = input_scaling
                best_bias_scaling = bias_scaling
                best_spectral_radius = spectral_radius
                best_memory_scaling = memory_scaling
                best_memory_units = memory_units
                best_input_scaling_m = input_scaling_m

                best_val_score = val_score
                print('{} - Best Score = {}'.format(i,best_val_score)) #print the best score so far
                #print the best hyper-parameters so far
                print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
                if val_score == 1.0:
                    break #early stopping if perfect accuracy is achieved
            # else: #this for debug :)
            #     print('{} - Score = {}'.format(i,val_score))
            #     print('----- leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(leaky, num_units, input_scaling, bias_scaling, spectral_radius, memory_scaling, memory_units, input_scaling_m))  

            
        # --- model selection end ---
        print('Model selection completed')        
            
        elapsed_model_selection_time = time()-initial_model_selection_time
        time_string = strftime("%Y/%m/%d %H:%M:%S", localtime())
        results_logger.write('model selection concluded at local time = '+ time_string+'\n')
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))

        #save the selected hyper-parameters
        with open(selected_hyperparameters_filename, 'wb') as f:
            pickle.dump((best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m), f)

        with open(accuracy_val_filename, 'wb') as f:
            pickle.dump(best_val_score, f)

        print('Selected hyper-parameters:')
        print('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))
        results_logger.write('Selected hyper-parameters:\n')
        results_logger.write('leaky = {}; num_units = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}\n'.format(best_leaky, num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m))

        #now set the hyper-parameters for the test phase
        leaky = best_leaky
        input_scaling = best_input_scaling
        bias_scaling = best_bias_scaling
        spectral_radius = best_spectral_radius
        memory_scaling = best_memory_scaling
        memory_units = best_memory_units
        input_scaling_m = best_input_scaling_m
        
        
    
    elif hyperparameters_test is not None:
        #in this case the hyper-parameters for the test phase are given
        leaky = hyperparameters_test['leaky']
        input_scaling = hyperparameters_test['input_scaling_hf']
        bias_scaling = hyperparameters_test['bias_scaling_hf']
        spectral_radius = hyperparameters_test['spectral_radius']
        memory_scaling = hyperparameters_test['memory_scaling_hf']
        memory_units = hyperparameters_test['memory_units']
        input_scaling_m = hyperparameters_test['input_scaling_m']
    
    else:
        print(f"--> Caricamento parametri dal precedente step: {selected_hyperparameters_filename}")
        if os.path.exists(selected_hyperparameters_filename):
            with open(selected_hyperparameters_filename, 'rb') as f:
                best_leaky, ms_num_units, best_input_scaling, best_bias_scaling, best_spectral_radius, best_memory_scaling, best_memory_units, best_input_scaling_m = pickle.load(f)
            
            leaky = best_leaky
            input_scaling = best_input_scaling
            bias_scaling = best_bias_scaling
            spectral_radius = best_spectral_radius
            memory_scaling = best_memory_scaling
            memory_units = best_memory_units
            input_scaling_m = best_input_scaling_m
        else:
            raise FileNotFoundError(f"ERRORE: File {selected_hyperparameters_filename} non trovato. Fare prima la Model Selection!")

        if os.path.exists(accuracy_val_filename):
                with open(accuracy_val_filename, 'rb') as f:
                    best_val_score = pickle.load(f)
                print(f"--> Validation Accuracy caricata: {best_val_score}")
        else:
                best_val_score = "N/A (File val_score non trovato)"

        

    #otherwise use the hyper-parameters found during model selection in a previous step
    
    print('Using the following hyper-parameters:')
    print('leaky = {}; input_scaling = {}; bias_scaling = {}; spectral_radius = {}; memory_scaling = {}; memory_units = {}; input_scaling_m = {}'.format(leaky, input_scaling, bias_scaling, spectral_radius, memory_scaling, memory_units, input_scaling_m))


    #repeat the experiments with the best hyper-parameters. evaluate on the test set
    #use the hyper-parameters found so far, and change the number of units in the non-linear reservoir

    acc_ts = [] #accuracy achieved on the test set
    acc_tr = []
    output_ts = [] #output of the model on the test set
    output_tr = []
    required_tr_time = [] #time required to train
    required_ts_time = [] #time required to test

    for num_units in Nh:
        #instantiate acc_ts for this number of units
        acc_ts.append([])
        acc_tr.append([])
        output_ts.append([])
        output_tr.append([])
        required_tr_time.append([])
        required_ts_time.append([])

        print('Testing the model with {} units'.format(num_units))
        
        energy_tr_list = []
        co2_tr_list = []
        energy_ts_list = []
        co2_ts_list = []

        for i in range(num_guesses):
            model = HFRMN_readoutCV_sparse_ideal(num_units, leaky = leaky,input_scaling = input_scaling,
                            bias_scaling = bias_scaling,spectral_radius = spectral_radius, 
                            memory_scaling = memory_scaling, units_m= memory_units, input_scaling_m = input_scaling_m,
                            cv = None)
            tracker_tr = EmissionsTracker(project_name=f"HFRMN_sparse_ideal_Train_guess_{i}", log_level="error",save_to_file=False)
            tracker_tr.start()
            initial_time_tr = time()

            model.fit(x_train_all, y_train_all)
            required_tr_time[-1].append(time()-initial_time_tr)

            tracker_tr.stop()
            energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
            co2_tr_list.append(tracker_tr.final_emissions_data.emissions)

            y_pred_train = model.compute_output(x_train_all)
            acc_train = model.evaluate(x_train_all, y_train_all)
            
            output_tr[-1].append(y_pred_train)
            acc_tr[-1].append(acc_train)
            
            ##inizializzo tracker test          
            tracker_ts = EmissionsTracker(project_name=f"HFRMN_sparse_ideal_Test_guess_{i}", log_level="error",save_to_file=False)
            tracker_ts.start()
            initial_time_ts = time()
            
            y_pred = model.compute_output(x_test)
            required_ts_time[-1].append(time()-initial_time_ts)

            tracker_ts.stop()
            energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
            co2_ts_list.append(tracker_ts.final_emissions_data.emissions)

            output_ts[-1].append(y_pred)
            
            #calculate the accuracy of the model
            acc = model.evaluate(x_test,y_test)
            #print the partial accuracy for this instance of the model
            print('Result for guess {} = {}'.format(i,acc))
            acc_ts[-1].append(acc)
            
        print('Results for {} units: MEAN {} STD {}'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        print('----- Accurancy (VAL): {}'.format(best_val_score))
        print('----- Accuracy (TR): MEAN {} STD {}'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        print('Model summary for {} units:'.format(num_units))
        print('trainable parameters = {}'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
        results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(num_units, np.mean(acc_ts[-1]),np.std(acc_ts[-1])))
        results_logger.write('----- Accurancy (VAL): {}\n'.format(best_val_score))
        results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr[-1]), np.std(acc_tr[-1])))
        results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time[-1]),np.std(required_tr_time[-1])))
        results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
        results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
        results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time[-1]),np.std(required_ts_time[-1])))
        results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
        results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
        results_logger.write('Model summary for {} units:\n'.format(num_units))
        results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.size + model.readout.intercept_.size))
        #results_logger.write('trainable parameters = {}\n'.format(model.readout.coef_.shape[0] * model.readout.coef_.shape[1] + model.readout.intercept_.shape[0]))
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        with open(model_selection_times_filename, 'wb') as f:
            #save the model selection times
            pickle.dump(elapsed_model_selection_time, f)
    with open(times_filename, 'wb') as f:
        #save the required times for training and testing, as well as the output of the model
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
    
    #print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    if hyperparameters_model_selection is not None:
        print('Accuracy on VL: {}'.format(best_val_score))
        print('Model selection time: {} seconds = {} minutes'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    print('Accuracies on TS: {}'.format(acc_ts))
        #print the average time for training and testing for each number of units
    for i in range(len(Nh)):
        print('Results for {} units:'.format(Nh[i]))
        print('Results: MEAN {} STD {}'.format(np.mean(acc_ts[i]),np.std(acc_ts[i])))
        print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time[i]),np.std(required_tr_time[i])))
        print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time[i]),np.std(required_ts_time[i])))
                
    
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    if hyperparameters_model_selection is not None:
        results_logger.write('Accuracy on VL: {}\n'.format(best_val_score))
        results_logger.write('Model selection time: {} seconds = {} minutes\n'.format(elapsed_model_selection_time, elapsed_model_selection_time/60))
    results_logger.close()


def get_trainable_parameters(log_path):
    #Reads the HFRMN_dense log and returns the number of trainable parameters.
    if not os.path.exists(log_path):
        print(f"Error: File {log_path} not found!")
        return None
        
    with open(log_path, 'r') as file:
        contenuto = file.read()
        # Search for the exact string 'trainable parameters = [NUMBER]"
        match = re.search(r'trainable parameters = (\d+)', contenuto)
        
        if match:
            return int(match.group(1))
        else:
            print(f"Error: Number of parameters not found in the file{log_path}.")
            return None

def calculate_gru_units(target_params, timesteps, features, num_classes):
   #Finds the number of GRU units needed to match the target parameters.

    for units in range(1, 1000):
        model = Sequential()
        model.add(Input(shape=(timesteps, features)))
        model.add(GRU(units))
        
        if num_classes == 2:
            model.add(Dense(1, activation='sigmoid'))
        else:
            model.add(Dense(num_classes, activation='softmax'))
            
        if model.count_params() >= target_params:
            return units
            
    return 100

def GRU_experiment_classification(results_path, 
                                  dataset, 
                                  log_path_hfrmn, 
                                  num_guesses=10, 
                                  epochs=50, 
                                  batch_size=32,
                                  patience=10, 
                                  suffix_model_type=''):
    
    #Dynamically sized GRU to match winning HFRMN_dense trainable parameters
    
    model_type = 'GRU' + suffix_model_type

    # Data extraction from the dataset dictionary
    x_train = dataset['x_train']
    y_train = dataset['y_train']
    x_test = dataset['x_test']
    y_test = dataset['y_test']
    dataset_name = dataset['name']

    print(patience,batch_size)
    # Reading parameters from the HFRMN_dense log
    target_params = get_trainable_parameters(log_path_hfrmn)
    if target_params is None:
        print("!!! Impossibile procedere senza il numero di parametri target. !!!")
        return

    # Calculating optimal GRU dimensions
    timesteps = x_train.shape[1]
    features = x_train.shape[2]
    num_classes = len(np.unique(y_train))
    
    gru_units = calculate_gru_units(target_params, timesteps, features, num_classes)
   
    print(f"-> Target HFRMN: {target_params} parametri.")
    print(f"-> Unità GRU ottimali trovate: {gru_units}")

    times_filename = os.path.join(results_path, 'times_' + model_type + '.p')
    accuracy_filename = os.path.join(results_path, 'accuracy_' + model_type + '.p')
    outputs_filename = os.path.join(results_path, 'outputs_' + model_type + '.p')
    results_logger_filename = os.path.join(results_path, 'results_logger_' + model_type + '.txt')

    results_logger = open(results_logger_filename, 'w')
    results_logger.write(f'Experiment with {model_type} on dataset {dataset_name} starting now\n')
    time_string_start = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('** local time = ' + time_string_start + '\n')
    results_logger.write(f'** Target params from HFRMN log: {target_params}\n')
    results_logger.write(f'** GRU units dynamically set to: {gru_units}\n\n')

    acc_ts = []
    output_ts = []
    required_tr_time = []
    required_ts_time = []

    energy_tr_list = []
    co2_tr_list = []
    energy_ts_list = []
    co2_ts_list = []
    acc_tr = []
    acc_val = []


    print(f'Testing the GRU model for {num_guesses} guesses...')
    
    for i in range(num_guesses):
        tf.keras.backend.clear_session()
        model = Sequential()
        model.add(Input(shape=(timesteps, features)))
        model.add(GRU(gru_units,
                      kernel_initializer='he_uniform', 
                      recurrent_initializer='orthogonal'))
        if num_classes == 2:
            model.add(Dense(1, activation='sigmoid'))
            loss_fn = 'binary_crossentropy'
        else:
            model.add(Dense(num_classes, activation='softmax'))
            loss_fn = 'sparse_categorical_crossentropy' 

        early_stopping = EarlyStopping(
            monitor='val_loss',         
            patience=patience,                 
            restore_best_weights=True,   
            verbose=1                    
        )

        custom_adam = Adam(learning_rate=1e-2)
        model.compile(optimizer=custom_adam, loss=loss_fn, metrics=['accuracy'])


        tracker_tr = EmissionsTracker(project_name=f"{model_type}_Train_guess_{i}", log_level="error", save_to_file=False)
        tracker_tr.start()
        initial_time_tr = time()

        history = model.fit(
                  x_train, 
                  y_train, 
                  validation_data=(dataset['x_val'], dataset['y_val']),
                  epochs=epochs, 
                  batch_size=batch_size, 
                  verbose=0,
                  shuffle=True,
                  callbacks=[early_stopping]
        )
       
        
        required_tr_time.append(time() - initial_time_tr)
        tracker_tr.stop()
        energy_tr_list.append(tracker_tr.final_emissions_data.energy_consumed)
        co2_tr_list.append(tracker_tr.final_emissions_data.emissions)

        acc_tr.append(history.history['accuracy'][-1])
        acc_val.append(history.history['val_accuracy'][-1])

        tracker_ts = EmissionsTracker(project_name=f"{model_type}_Test_guess_{i}", log_level="error", save_to_file=False)
        tracker_ts.start()
        initial_time_ts = time()
        
        y_pred_probs = model.predict(x_test, verbose=0)
        
        required_ts_time.append(time() - initial_time_ts)
        tracker_ts.stop()
        energy_ts_list.append(tracker_ts.final_emissions_data.energy_consumed)
        co2_ts_list.append(tracker_ts.final_emissions_data.emissions)
        
        if num_classes == 2:
            y_pred = (y_pred_probs > 0.5).astype(int).flatten()
        else:
            y_pred = np.argmax(y_pred_probs, axis=1)
        print(f"Valori unici predetti al guess {i}: {np.unique(y_pred)}")    
        output_ts.append(y_pred)
        
        acc = accuracy_score(y_test, y_pred)
        print(f'Result for guess {i} = {acc:.4f}') 
        acc_ts.append(acc)
    print('Batch_size= {}, patience= {}'.format(batch_size,patience))
    print('Results for {} units: MEAN {} STD {}'.format(gru_units, np.mean(acc_ts), np.std(acc_ts)))
    print('----- Accuracy (TR): MEAN {} STD {}'.format(np.mean(acc_tr), np.std(acc_tr)))
    print('----- Accuracy (VAL): MEAN {} STD {}'.format(np.mean(acc_val), np.std(acc_val)))
    print('----- required time (TR): MEAN {} STD {}'.format(np.mean(required_tr_time), np.std(required_tr_time)))
    print('----- consumed energy kWh (TR): MEAN {} STD {}'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
    print('----- emitted CO2 kg (TR):      MEAN {} STD {}'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
    print('----- required time (TS): MEAN {} STD {}'.format(np.mean(required_ts_time), np.std(required_ts_time)))
    print('----- consumed energy kWh (TS): MEAN {} STD {}'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
    print('----- emitted CO2 kg (TS):      MEAN {} STD {}'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
    print('Model summary for {} units:'.format(gru_units))
    print('trainable parameters = {}'.format(model.count_params()))
    
    results_logger.write('Results for {} units: MEAN {} STD {}\n'.format(gru_units, np.mean(acc_ts), np.std(acc_ts)))
    results_logger.write('----- Accuracy (TR): MEAN {} STD {}\n'.format(np.mean(acc_tr), np.std(acc_tr)))
    results_logger.write('----- Accuracy (VAL): MEAN {} STD {}\n'.format(np.mean(acc_val), np.std(acc_val)))
    results_logger.write('----- required time (TR): MEAN {} STD {}\n'.format(np.mean(required_tr_time), np.std(required_tr_time)))
    results_logger.write('----- consumed energy kWh (TR): MEAN {} STD {}\n'.format(np.mean(energy_tr_list), np.std(energy_tr_list)))
    results_logger.write('----- emitted CO2 kg (TR):      MEAN {} STD {}\n'.format(np.mean(co2_tr_list), np.std(co2_tr_list)))
    results_logger.write('----- required time (TS): MEAN {} STD {}\n'.format(np.mean(required_ts_time), np.std(required_ts_time)))
    results_logger.write('----- consumed energy kWh (TS): MEAN {} STD {}\n'.format(np.mean(energy_ts_list), np.std(energy_ts_list)))
    results_logger.write('----- emitted CO2 kg (TS):      MEAN {} STD {}\n'.format(np.mean(co2_ts_list), np.std(co2_ts_list)))
    results_logger.write('Model summary for {} units:\n'.format(gru_units))
    results_logger.write('trainable parameters = {}\n'.format(model.count_params()))
    
    time_string_end = strftime("%Y/%m/%d %H:%M:%S", localtime())
    results_logger.write('*** experiments concluded at local time = '+ time_string_end+'\n')
    
    with open(times_filename, 'wb') as f:
        # save the required times for training and testing
        pickle.dump((required_tr_time, required_ts_time), f)
    with open(accuracy_filename, 'wb') as f:
        pickle.dump(acc_ts, f)      
    with open(outputs_filename, 'wb') as f:
        pickle.dump(output_ts, f) 
        
    
    # print some final results
    print('Results:')
    print('Start time: '+time_string_start)
    print('End time: '+time_string_end)
    print('Accuracies on TS: {}'.format(acc_ts))
    
    # print the average time for training and testing (adattato per 1 sola unit per la GRU)
    
    print('Results for {} units:'.format(gru_units))
    print('Results: MEAN {:.4f} STD {:.4f}'.format(np.mean(acc_ts), np.std(acc_ts)))
    print('----- required time (TR): MEAN {:.4f} STD {:.4f}'.format(np.mean(required_tr_time), np.std(required_tr_time)))
    print('----- required time (TS): MEAN {:.4f} STD {:.4f}'.format(np.mean(required_ts_time), np.std(required_ts_time)))
                
    results_logger.write('** Results:\n')
    results_logger.write('Start time: '+time_string_start+'\n')
    results_logger.write('End time: '+time_string_end+'\n')
    results_logger.close()
    


##
# Parameters for the experiments
num_guesses = 10 #number of reservoir guesses for final evaluation after model selection
max_trials = 500 #number of configurations to be sampled (randomly) during model selection --> use around 500 for real experiments
num_guesses_ms = 1 #number of guesses needed for model selection (in this case even 1 is sufficient, to speed up the process, but can be increased)
max_time = 60*60*10 #number of seconds that a model selection process is allowed to last = 10 hours



hyperparameters_model_selection = {
    'spectral_radius' : [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    'input_scaling' : [0.001,0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0],
    'input_scaling_hf' : [10, 100, 500, 1000, 1500, 2000, 2500, 5000],
    'inter_scaling' : [0.001, 0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0],
    'inter_scaling_hf' : [0.001, 0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0],
    'bias_scaling' : [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'bias_scaling_hf' : [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
    'leaky' : [0.001, 0.01, 0.1, 1.0],
    'p': [1, 5],
    'dt': [0.001, 0.01, 0.1],
    'gamma': [0.5, 0.8, 0.95, 1],
    'alpha' : [0, 0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.999, 0.9999, 1],
    'beta': [0.0001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.999, 0.9999, 1, 1.1, 1.2],
    'gamma_eu': [0.0001, 0.001, 0.01, 0.1, 1.0],
    'epsilon': [0.0001, 0.001, 0.01, 0.1, 1.0],
    'recurrent_scaling' : [0.001,0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0],
    # specific to RMN
    'spectral_radius_m' : [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    #'memory_units' : [10, 50, 100, 200, 300],
    'memory_units' : [32,64,128,256],
    'input_scaling_2' : [0.001,0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0],
    'input_scaling_m' : [0.001, 0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0], #this is the input scaling of the memory cell
    'memory_scaling' : [0.001,0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0], #this is the scaling of the connection from the memory cell to the non-linear reservoir
    'memory_scaling_hf' : [1, 10, 100, 500, 1000, 1500, 2000, 2500, 5000], #this is the scaling of the connection from the memory cell to the non-linear reservoir
    'input_scaling_2_hf' : [0,10, 100, 500, 1000, 1500, 2000, 2500, 5000]
}



##### Here start the experiments on the classification datasets #####

experiment_name = 'temp' # change to the name of the pool of experiments
dataset_names = [
 
                    'Adiac',
                    'ArticularyWordRecognition',
                    'ChlorineConcentration',
                    'Coffee',
                    'ECG5000',
                    'EMOPain', 
                    'Epilepsy', 
                    'FaceAll',
                    'FordA', 
                    'GunPoint',
                    'ItalyPowerDemand',
                    'JapaneseVowels', 
                    'Libras',
                    'ShapesAll',
                    'SwedishLeaf', 
                    'SyntheticControl',
                    'UMD',
                    'Wafer',
                    'Worms'
                ]
if __name__ == "__main__":
    if not os.path.exists("./results"):
        os.makedirs("./results")
    
    for dataset_name in dataset_names:
        print('*** Experiment with dataset {} starting now ***'.format(dataset_name))
        #load the dataset
        
        x_train_all_aeon, y_train_all_aeon = load_classification(name=dataset_name, split = 'train')
        x_test_aeon, y_test_aeon = load_classification(name=dataset_name, split = 'test')

        x_train_all = np.transpose(x_train_all_aeon, (0, 2, 1))
        x_test = np.transpose(x_test_aeon, (0, 2, 1))
        
        _,y_train_all = np.unique(y_train_all_aeon,return_inverse=True)
        _,y_test = np.unique(y_test_aeon,return_inverse=True)

        #split the training set into training and validation
        x_train, x_val, y_train, y_val = train_test_split(x_train_all, y_train_all, test_size=0.33, random_state=42, stratify = y_train_all)


        # --------------------------------------------------------------------------------------------------------
        # optional part in which we reorganize the dataset into train/val/test and we apply a standard scaler
        # (in alternative, you can apply the normalization already to the organized dataset, without reorganizing it here, to preserve the original splits)

        x_all = np.concatenate((x_train_all, x_test), axis=0)
        y_all = np.concatenate((y_train_all, y_test), axis=0)
        x_train_all, x_test, y_train_all, y_test = train_test_split(x_all, y_all, test_size=0.33, random_state=42, stratify = y_all)
        x_train, x_val, y_train, y_val = train_test_split(x_train_all, y_train_all, test_size=0.33, random_state=42, stratify = y_train_all)
        
        x_reshaped = x_train_all.reshape(-1, x_train_all.shape[2])
        scaler = StandardScaler()
        x_train_all = scaler.fit_transform(x_reshaped).reshape(x_train_all.shape)
        x_train = scaler.transform(x_train.reshape(-1, x_train.shape[2])).reshape(x_train.shape)
        x_val = scaler.transform(x_val.reshape(-1, x_val.shape[2])).reshape(x_val.shape)
        x_test = scaler.transform(x_test.reshape(-1, x_test.shape[2])).reshape(x_test.shape)
        # --------------------------------------------------------------------------------------------------------
        print('Dataset shapes after re-organization and normalization:')
        print('x_train_all:', x_train_all.shape)
        print('x_train:', x_train.shape)
        print('x_val:', x_val.shape)
        print('x_test:', x_test.shape)
        
        dataset = {
            'x_train_all' : x_train_all,
            'y_train_all' : y_train_all,
            'x_train' : x_train,
            'y_train' : y_train,
            'x_val' : x_val,
            'y_val' : y_val,
            'x_test' : x_test,
            'y_test' : y_test,
            'name' : dataset_name
        }

        #create the results directory
        general_folder_name = 'experimental_results'
        results_path = general_folder_name + '/' + experiment_name+'/'+dataset_name
        
        if not os.path.exists(results_path):
            os.makedirs(results_path)

        # prepare the number of units for the experiments -------------------
        Nh_ms = 128 #number of units for the model selection
        Nh_assessment = [512]# this is an array that can be used to perform the assessment of the
        # model with a different number of units
        # e.g., the model seletion csan be performed with 128 units and then the experiments can be done with
        # 128, 256, 512, etc.
        # at the moment, we just use 128 units for the experiments (both model selection and assessment)
        
        # this one can also be usedo perform experiments with a specific number of memory units
        # here the number of memory units is set to be equal to the length of the input sequences
        # hyperparameters_model_selection['memory_units']  = [x_train.shape[1]] 
        # --------------------------------------------------------------------
        
    
        #perform the experiments with the models
        num_samples = x_train.shape[0]
        seq_length = x_train.shape[1]
        
        np.random.seed(42)
        tf.random.set_seed(42)

        #print the shape of the input
        # print('shape of the input: {}'.format(x_train.shape))

        # print(max_trials)
        # ### first the hardware-friendly models ###
       
        # print("testing HFESN")
        # HFESN_experiment_classification(results_path,dataset,
        #             hyperparameters_model_selection = hyperparameters_model_selection,
        #             hyperparameters_test= None,
        #             Nh = Nh_assessment,
        #             Nh_model_selection= Nh_ms,
        #             max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #             max_time = max_time,
        #             suffix_model_type = '')
        
        
        # HW-friendly Deep ESN experiments - here we use an explicit number of layers    
        # and then we can compare the results among the different depths
        # still possibly being able to report the performance with increasing number of layers
        # print("testing HFDeepESN2l")
        # HFDeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 2,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '2l')
        #The same goes in the following for 3, 4, and 5 layers

        # print("testing HFDeepESN3l")
        # HFDeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 3,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '3l')

        # HFDeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 4,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '4l')
        # print("testing HFDeepESN5l")
        # HFDeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 5,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '5l')


        ### same below for the ideal models ###

        # HFESN ideal experiment#
        # HFESN_ideal_experiment_classification(results_path,dataset,
        #                 hyperparameters_model_selection = hyperparameters_model_selection,
        #                 hyperparameters_test= None,
        #                 Nh = Nh_assessment,
        #                 Nh_model_selection= Nh_ms,
        #                 max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                 max_time = max_time,
        #                 suffix_model_type = '')

        # HFDeepESN ideal experiments - here we use an explicit number of layers    
        # and then we can compare the results among the different depths
        # still possibly being able to report the performance with increasing number of layers

        # HFDeepESN_ideal_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 2,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '2l')
        
        # HFDeepESN_ideal_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 3,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '3l')
        # HFDeepESN_ideal_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 4,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '4l')
        # HFDeepESN_ideal_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 5,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '5l')

        # # # Conventional ESN and DeepESN experiments
        # print(max_trials)
        # ## first the hardware-friendly models ###        
        # print("testing ESN")
        # ESN_experiment_classification(results_path,dataset,
        #                 hyperparameters_model_selection = hyperparameters_model_selection,
        #                 hyperparameters_test= None,
        #                 Nh = Nh_assessment,
        #                 Nh_model_selection= Nh_ms,
        #                 max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                 max_time = max_time,
        #                 suffix_model_type = '')


        
        # same considerations about the depth as above

        # DeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 2,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '2l')
        
        # DeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 3,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '3l')
        
        # DeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 4,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '4l')
        
        # DeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 5,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '5l')


        ### other models ###
        # print("testing MF_ESN")
        # MF_ESN_experiment_classification(results_path,dataset,
        #                 hyperparameters_model_selection = hyperparameters_model_selection,
        #                 hyperparameters_test= None,
        #                 Nh = Nh_assessment,
        #                 Nh_model_selection= Nh_ms,
        #                 max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                 max_time = max_time,
        #                 suffix_model_type = '')
        

        # ResESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '')


        
        # print("testing EUSN")
        # EuSN_experiment_classification(results_path,dataset,
        #                 hyperparameters_model_selection = hyperparameters_model_selection,
        #                 hyperparameters_test= None,
        #                 Nh = Nh_assessment,
        #                 Nh_model_selection= Nh_ms,
        #                 max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                 max_time = max_time,
        #                 suffix_model_type = '')
    
        

        # RingDeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '')

        # RingDeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 2,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '2l')
        
        # RingDeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 3,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '3l')
        
        # RingDeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 4,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '4l')
        
        # RingDeepESN_experiment_classification(results_path,dataset,
        #                  hyperparameters_model_selection = hyperparameters_model_selection,
        #                  hyperparameters_test= None,
        #                  Nh = Nh_assessment,
        #                  Nh_model_selection= Nh_ms,
        #                  num_layers = 5,
        #                  max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                  max_time = max_time,
        #                  suffix_model_type = '5l')
        
    
        # print("testing RMN")
        # RMN_experiment_classification(results_path,dataset,
        #                 hyperparameters_model_selection = hyperparameters_model_selection,
        #                 hyperparameters_test= None,
        #                 Nh = Nh_assessment,
        #                 Nh_model_selection= Nh_ms,
        #                 max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #                 max_time = max_time,
        #                 suffix_model_type = '')
    
       

        
        #experiments with the elementary version of HF-RMN ###
        
        # print("testing dense")
        # HFRMN_experiment_classification_dense(results_path,dataset,
        #             hyperparameters_model_selection = hyperparameters_model_selection,
        #             hyperparameters_test= None,
        #             Nh = Nh_assessment,
        #             Nh_model_selection= Nh_ms,
        #             max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #             max_time = max_time,
        #             suffix_model_type = '_dense')
    
        # print("testing dense_ideal")
        # HFRMN_experiment_classification_dense_ideal(results_path,dataset,
        #             hyperparameters_model_selection = hyperparameters_model_selection,
        #             hyperparameters_test= None,
        #             Nh = Nh_assessment,
        #             Nh_model_selection= Nh_ms,
        #             max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #             max_time = max_time,
        #             suffix_model_type = '_dense_ideal')
        
        # print("testing sparse")
        # HFRMN_experiment_classification_sparse(results_path,dataset,
        #             hyperparameters_model_selection = hyperparameters_model_selection,
        #             hyperparameters_test= None,
        #             Nh = Nh_assessment,
        #             Nh_model_selection= Nh_ms,
        #             max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #             max_time = max_time,
        #             suffix_model_type = '_sparse')
        
        # print("testing sparse_ideal")
        # HFRMN_experiment_classification_sparse_ideal(results_path,dataset,
        #             hyperparameters_model_selection = hyperparameters_model_selection,
        #             hyperparameters_test= None,
        #             Nh = Nh_assessment,
        #             Nh_model_selection= Nh_ms,
        #             max_trials = max_trials, num_guesses = num_guesses, num_guesses_ms = num_guesses_ms,
        #             max_time = max_time,
        #             suffix_model_type = '_sparse_ideal')

        
        
        # nome_log_hfrmn = f"results_logger_HFRMN_dense.txt" 
        # percorso_esatto_log = os.path.join(results_path, nome_log_hfrmn)
        # print("testing GRU")
        # GRU_experiment_classification(
        #     results_path=results_path,
        #     dataset=dataset,
        #     log_path_hfrmn=percorso_esatto_log,
        #     num_guesses=10,  
        #     epochs=5000,      
        #     batch_size=16,
        #     patience = 200
        # )