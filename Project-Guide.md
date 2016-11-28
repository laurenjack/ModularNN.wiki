
### Motivation

The purpose of ModularNN is to have an extremely flexible and simple project for prototyping new ideas in Neural Networks. It is built entirely in python, using little more than numpy. While this inhibits performance, it gives the user greater control to implement new NN features easily. This guide uses the noisy-OR and noisy-AND activations to demonstrate the workings of this project.

### The Network Package

The network package contains the core SGD and backProp algorithms, as well as the code for the activation functions, various optimisers and Dropout schemes. Of central importance are the files _network_runner.py_ and _network.py_. To summarise, the responsibility of _network.py_ if to maintain the state of the network and implement SGD and backProp, whilst the responsibility of _network_runner.py_ is to feed the network examples for training and keep track of the accuracy on the validation/test set.

### Getting Started

To run _tutorial_example.py_, either run it seamlessly from the free [PyCharm IDE](https://www.jetbrains.com/pycharm/) or:

1. Start a bash terminal
2. Enter the following: `export PYTHONPATH=$PYTHONPATH:/path/to/project/onyour/machine/ModularNN/`
3. Change directory to the network package, `ModularNN/srcNN/network`
4. Enter the following: `python tutorial_example.py`
5. Don't expect to see anything until after the first epoch of training

Before delving into the inner workings of ModularNN, I refer the reader to the file _tutorial_example.py_ This file will give the reader a feel for how to use ModularNN to train a network and is heavily commented with crucial info, i.e. go there **now!**

### The Network Factory

_network_factory.py_ can be found in the network package, and is responsible for constructing all networks. The most important function in this file is _mix_network_, lets take a look at its signature:

[mix_network](https://github.com/laurenjack/ModularNN/blob/master/srcNN/network/network_factory.py#L8-L37)

This function provides a simple way to create a fairly complicated network. For adding activation functions/optimisers, the user is referred to the factory methods within _network_factory.py_, the template provided by the current activations should be a good starting point.

### Activations and Optimisers

Take a look at the file [activations.py](https://github.com/laurenjack/ModularNN/blob/master/srcNN/network/activations.py)

The super class Activation specifies the general contract for an activation function (technically all activations in a given layer). BackProp is a finicky algorithm to get right, so we get it right once in _network.py_. Specifying a class for each activation that implements it behavior in the network allows us to effortlessly implement and test new activations. Notice how this contract is used in the [feedforward](https://github.com/laurenjack/ModularNN/blob/master/srcNN/network/network.py#L21-L26) and [backProp](https://github.com/laurenjack/ModularNN/blob/master/srcNN/network/network.py#L62-L87) functions of _network.py_.

Notice that each layer also has it's own optimiser. This was implemented because novel activation function such as Noisy-OR and Noisy-AND are likely to need their own learning rates. Furthermore, these logical activations need a special version of sgd that keeps their weights and biases positive. At this point it is worth taking a look at the [optimisers](https://github.com/laurenjack/ModularNN/blob/master/srcNN/network/optimizers.py)

### Some important points:

* At this point, the only final layer activations that should be used are _linear_ and _softmax_ outputs. If you use a _linear_ final layer, the cost function is effectively quadratic. If you use a _softmax_ final layer, the cost function is effectively the cross-entropy cost function. Using say _Noisy-AND_ in the last layer will still work, but the effective cost function would be something else entirely. I intend to remedy this soon.

 


