# Welcome to the Artificial Intelligence Workshop!

## Discussion

* What does Artificial Intelligence mean to you? What examples do you think of?
  * Google's Alpha Go
  * Self driving cars
  * Video game AI
  * What else?
* What do you expect to get out of this? Why are you here?
  * have you done anything already? what have you looked at?
* What is the difference between alpha go and deep blue?
  * what is the fundamental difference between chess and go? Why is go so hard?
  * brute force searching / expert rules and algorithms / machine learning / genetic algorithms
* 
* Buzzwords associated with AI you may have heard:
  * Deep Learning
  * Machine Learning
  * Computer Vision
  * Neural Network
  * Convolution Network
  * Genetic Algorithm
  * Big Data

## Intro to AI

* prerequisite: 
  * *familiarity* with calculus, especially conceptual understand of what a derivative is. 
  * what a vector is -> [quick intro](https://www.mathsisfun.com/algebra/vectors.html) just know *what* they are, not even how to math with them. the term may be used a bit.
  * (optional) familiarity with derivatives in multi-dimensional spaces, aka gradients

Artificial intelligence is a difficult topic to talk about. There are many different types of AI, and many different definitions of what AI is. The focus of this workshop is on machine learning, especially with neural networks. We will explain what machine learning is, what neural networks are, and how neural networks and machine learning are used to solve tough problems in the real world. After an introduction, we will as a group walk through a fairly simple example of using a neural network to learn to classify images of letters, correctly identifying the letter in the image. After that, you are on your own to follow the labs for several other AI examples. Toward the end, we will discuss more about AI, and how our perspective may have changed in this short time we have. We hope you all have fun!

#### So what is machine learning and how does it work?

##### Disclaimer: Math Ahead!
* Machine Learning is using a computer to **learn** over time how to solve a problem. In other words, it was not **programmed** to solve the problem, it was programmed to **learn** to solve the problem on its own.
  * many real problems are very difficult to program a solution for (ex. how do you play go? There are experts in go, but we can't easily formulate their intuition, knowledge and experience as a series of computations)
  * this is the heart of AI -> Programming is an excercise in reforming what we know ourselves in a form a computer can use to do something. Things that are easy to forumlate as a series of steps lend themselves well to computer programs. However as you probably are aware, things we take for granted are often very difficult to represent as a computer program.
  * By letting the computer find its own way to solve a problem, we no longer have to do all the hard work ourselves. However, this isn't a silver bullet. There are many problems that are better left to programmers, and there is still a lot of work in formulating a given prolem as a ML task, as we will see. 
* Think of *learning* as finding the representation of a function that you do not know
  * concrete ex regression
  * imagine the function of the best action to take at any given time in a video game
  * **any** function, input -> output
  * input is a 64x64 image? output is what animal is in the image?
  * input is a list of 1000 characters? output is the next character?
  * input is a list of 144 characters? output is what tv show it is about, or just if it is about a tv show?
  * this is the basic understanding to ML
* Machine learning is the idea that we can use computers to 'learn' these representations. But how does this work?
  * We use a model - ex linear function - with a number of tweakable parameters - ex slope & intercept
  * We could try randomly picking parameters and picking the best out of 100
  * We could try randomly mutating paramaters a la genetic algorithms
* introducing SGD:
  * 'climbing a hill' of the loss function
    * loss functions such as MSE
  * at any given point, we need to find a direction to move to
  * use gradients, talk about derivatives, ex using linear regression
    * recall derivative is the 'slope' of a function at a given point, x, or the *rate of change* ( f'(x) )
    * **gradient** -> [indepth explanation](https://betterexplained.com/articles/vector-calculus-understanding-the-gradient/)
      * vector of all of the **partial derivatives** -> rate of change wrt one variable
      * can be thought of as a tangent **plane** rather than tangent **line**
      * is a vector that points in the direction of greatest change
* Where do neural networks come in?
  * what is a neural network?
    * simple construction of simple mathematical units called neurons
    * construct large networks of these neurons
    * when we arrange them in layers, the computation of the network is computationally simple, aka not complex, or simply **fast**
    * most importantly, the **derivative** is easy to compute as well.
    * call them Artificial Neural Networks, aka ANN
* by using ANNs, SGD is simple
  * backprop algo can calculate the derivative of the err func. wrt. the parameters.
  * ANN are simply being used as a **model** and is certainly not the *only* model.
  * ex. linear regression can be thought of as an ANN
  * the 'function space' can have millions of dimensions to it - aka parametersm whereas linear regression only has 2 dimensions, slope & intercept
* many classes of ANNs
  * what do you use as your neurons? -> linear w/ sigmoid activation?
  * how are they organized? stacked layers? completely connected? can the network output be used as input?
  * how many neurons do you have? how many *layers* do you have?
  * breifly introduce RNN and CNN -> just classes of ANNs
  * *takeaway is that ANNs are just a broad class of **functions** that have many **parameters** *

## Work through a real problem

as a group, we will work through the letter classification problem to get a concrete understanding of how this all works and the implications of what we've just talked about, as well as get practical experience with python, tflearn, and ANN before you start working on your own.

## Wrapup discussion and final remarks

* What challenges are there with ML?
  * does it work for every problem?
  * what makes some problems better suited for ML vs. traditional AI or fixed programs?
  * how do we deal with local optima? is this even a problem?
* How does our intuition change as the dimensionality of a problem goes up?
  * more and more *knobs* so to speak to fiddle with
  * Can there be too many knobs? is so, how do we find the right amount?
* What do you know now that you didn't know 3 hours ago?
  * more importantly, what do you *understand* now that you didn't 3 hours ago?
* If you had to explain everything you just did in a few sentences to someone how would you do it?
* What aspects of AI fascinate you?
  * what problems do you want to solve?
  * what algorithms do you think are awesome?

# Codelab menu

First thing you will need to do is login and install some libraries on csx. Follow the guide [[here|Getting Setup]]

* Classification Problem - recognizing characters from an image - aka Optical Character Recognition
* Reinforcement Learning - learn by doing, and failing several thousand times, to ??? do something cool?
* Convolution Networks - computer vision image recognition?
* LSTM Generator - let your computer write code for you!
* Movie review classifier - teach your computer how to interpret movie reviews so it knows what not to watch (uses pretrained network)
* spiral classifier? - shows the effects of having more layers nicely, how a model can overfit, etc.
  * [example](https://github.com/tflearn/tflearn/blob/master/examples/notebooks/spiral.ipynb)
