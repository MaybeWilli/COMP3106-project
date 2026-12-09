## COMP3106 Project

This final project uses standardized U.S gas prices and inflation in a neural network to try and determine the winner in each state for the Presidential and Midterm elections. The model uses one hidden layer with 8 neurons, a ReLu actiation layer, and a single output neuron. States with inconclusive winners are skipped. 

F1 scores on random seed: R F1=0.842, D F1=0.889, macro F1=0.865


Installation:
```
pip install torch
pip install openpyxl
```

Model training:
```
python3 train_election_model.py
```

Inference:
```
python predict.py
```

