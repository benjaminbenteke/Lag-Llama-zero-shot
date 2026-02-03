# Problem understanding

# Install the Project

```
git clone https://github.com/benjaminbenteke/Lag-Llama_Model1.git 
```

```
cd Lag-Llama_Model1
```

```
git clone -b update-gluonts https://github.com/time-series-foundation-models/lag-llama/

```
# Virtual environment

## Mac OS

### Create virtual environment 

```
python3 -m venv llama_env
```
### Activate your environment 

```
source llama_env/bin/activate
```

# Requirement installations
To run this, make sure to install all the requirements by:

```
python3 -m pip install --upgrade pip
```

```
pip install -r ./lag-llama/requirements.txt

```

```
pip install gluonts==0.14.4
```
# Running the model

```
python3 main.py
```

# **Lag-Llama Zero-Shot**
We create a function for Lag-Llama inference that we can reuse for all different types of dataset below. This function returns the predictions for the given **prediction horizon**. The forecast will be of shape (**num_samples**, **prediction_length**), where num_samples is the number of **samples** sampled from the predicted probability distribution for each timestep.



## Important Points to Note

1. The prediction function provided in this notebook performs a prediction autoregressively for the last prediction_length steps in the dataset passed.

For the time being, if you would like to perform prediction, please include in the CSV/dataframe the timestamps you want to perform prediction for (with a dummy value), and set the prediction length to the required horizon.

2. Please keep in mind that Lag-Llama needs a minimum **context** of 32 timestamps before the prediction timestamp starts. Beyond the 32 timestamps, Lag-Llama can use a context of upto 1092 more timestamps in history for the lags - this part is optional but you will find that as you give more context upto (32+) 1092 timestamps, Lag-Llama's performance will improve.

The **context length** passed below should not be changed and kept at 32 nevertheless. Lag-Llama will automatically use context beyond 32 for the lags, if available.


# Explanations of the outputs:
`forecasts` is a list of size num_series where `num_series` is the number of time series in your dataset. The samples can be accessed with the .samples object from each forecast.

`tss` is the ground truth time series, which is useful to visualize when plotting. You can ignore it otherwise.


* SampleForecast = probabilistic forecast with multiple sampled paths.

* samples array = main data: shape (num_samples, prediction_length).

* start_date tells you when the forecast starts in time.

* item_id identifies the time series in multi-series datasets.


This makes it easy to compute:

    * Mean prediction for each time step: samples.mean(axis=0)

    * Prediction intervals (e.g., 5%-95% quantiles): np.percentile(samples, [5,95], axis=0)


info  Optional metadata. Here it’s None. Could store extra info about the forecast.
item_id Identifier for the time series. Here 'A' indicates which series this forecast belongs to.
samples A NumPy array containing the sampled forecast paths:
    * Shape = (num_samples, prediction_length)
    * Each row = a single sample path of length prediction_length
    * Each column = a specific time step forecast across samples.
start_date  The timestamp of the first predicted time step. Here '2021-01-10 22:00' with frequency 'h' (hourly).


# Things to change:
* RoPE: True or False
* context_length: 32, 64, 128, 256, 512, 1064
