# Welcome to the Artificial Intelligence Workshop!

## Discussion

* What does Artificial Intelligence mean to you? What examples do you think of?
  * Google's AlphaGo
  * Self-driving cars
  * Video game AI
  * What else?
* What do you expect to get out of this? Why are you here?
  * Have you done anything already? What have you looked at?
* What is the difference between AlphaGo and Deep Blue?
  * What is the fundamental difference between chess and Go? Why is Go so hard?
  * Brute force searching / expert rules and algorithms / machine learning / genetic algorithms
* Buzzwords associated with AI you may have heard:
  * Deep Learning
  * Machine Learning
  * Computer Vision
  * Neural Network
  * Convolution Network
  * Genetic Algorithm
  * Big Data

## Intro to AI

* Prerequisites:
  * *Familiarity* with calculus, especially a conceptual understanding of what a derivative is.
  * What a vector is -> [quick intro](https://www.mathsisfun.com/algebra/vectors.html) -- just know *what* they are, not even how to math with them. The term may be used a bit.
  * _(optional)_ Familiarity with derivatives in multi-dimensional spaces, aka gradients

Artificial intelligence is a difficult topic to talk about. There are many different types of AI, and many different definitions of what AI is. The focus of this workshop is on machine learning, especially with neural networks. We will explain what machine learning is, what neural networks are, and how neural networks and machine learning are used to solve tough problems in the real world. After an introduction, we will as a group walk through a fairly simple example of using a neural network to learn to classify images of letters, correctly identifying the letter in the image. After that, you are on your own to follow the labs for several other AI examples. Toward the end, we will discuss more about AI and how our perspective may have changed in this short time we have. We hope you all have fun!

#### So what is machine learning and how does it work?

##### Disclaimer: Math Ahead!
* Machine Learning is using a computer to **learn** over time how to solve a problem. In other words, it was not **programmed** to solve the problem, it was programmed to **learn** to solve the problem on its own.
  * Many real problems are very difficult to program a solution for (ex: How do you play go? There are experts in go, but we can't easily formulate their intuition, knowledge and experience as a series of computations)
  * This is the heart of AI: programming is an exercise in reforming what we know ourselves in a form a computer can use to do something. Things that are easy to formulate as a series of steps lend themselves well to computer programs. However, as you probably are aware, things we take for granted are often very difficult to represent as a computer program.
  * By letting the computer find its own way to solve a problem, we no longer have to do all the hard work ourselves. However, this isn't a silver bullet. There are many problems that are better left to programmers, and there is still a lot of work in formulating a given problem as a ML task, as we will see.
* Think of *learning* as finding the representation of a function that you do not know
  * Concrete ex: regression
  * Imagine the function of the best action to take at any given time in a video game
  * **Any** function: input -> output
  * Input is a 64x64 image, output is which animal is in the image.
  * Input is a list of 1000 characters, output is the next character.
  * Input is a list of 144 characters, output is which TV show it is about, or just if it is about a TV show.
  * This is the basic understanding to ML.
* Machine learning is the idea that we can use computers to 'learn' these representations. But how does this work?
  * We use a model - ex: linear function - with a number of tweakable parameters - ex: slope & intercept
  * We could try randomly picking parameters and picking the best out of 100
  * We could try randomly mutating parameters à la genetic algorithms
* Introducing *stochiastic gradient descent* (SGD):
  * 'Climbing a hill' of the loss function
    * Loss functions such as *mean squared error* (MSE)
  * At any given point, we need to find a direction to move to
  * Use gradients, talk about derivatives, ex using linear regression
    * Recall derivative is the 'slope' of a function at a given point, x, or the *rate of change* (*f'(x)*)
    * **Gradient** -> [indepth explanation](https://betterexplained.com/articles/vector-calculus-understanding-the-gradient/)
      * Vector of all of the **partial derivatives** -> rate of change with regards to one variable
      * Can be thought of as a tangent **plane** rather than tangent **line**
      * Is a vector that points in the direction of greatest change
* Where do neural networks come in?
  * What is a *neural network*?
    * Simple construction of simple mathematical units called *neurons*
    * Construct large networks of these neurons
    * When we arrange them in layers, the computation of the network is computationally simple, aka not complex, or simply **fast**
    * Most importantly, the **derivative** is easy to compute as well.
    * Call them *Artificial Neural Networks*, aka ANN
* By using ANNs, SGD is simple
  * The *backpropagation algorithm* can calculate the derivative of the error function with regards to the parameters.
  * ANN is simply being used as a **model** and is certainly not the *only* model.
  * Ex: linear regression can be thought of as an ANN
  * The *'function space'* can have millions of dimensions to it - aka parameters - whereas linear regression only has 2 dimensions: slope & intercept
* Many classes of ANNs
  * What do you use as your neurons? -> linear with sigmoid activation?
  * how are they organized? stacked layers? completely connected? can the network output be used as input?
  * How many neurons do you have? How many *layers* do you have?
  * Briefly introduce *recurrent neural networks* (RNNs) and *convolutional neural networks* (CNNs) -> just classes of ANNs
  * *The takeaway is that ANNs are just a broad class of __functions__ that have many __parameters__*

## Work through a real problem

As a group, we will work through the letter classification problem to get a concrete understanding of how this all works and the implications of what we've just talked about, as well as get practical experience with Python, TFLearn, and ANNs before you start working on your own.

## Wrap up discussion and final remarks

* What challenges are there with ML?
  * Does it work for every problem?
  * What makes some problems better suited for ML vs. traditional AI or fixed programs?
  * How do we deal with local optima? Is this even a problem?
* How does our intuition change as the dimensionality of a problem goes up?
  * More and more *knobs* so to speak to fiddle with
  * Can there be too many knobs? is so, how do we find the right amount?
* What do you know now that you didn't know 3 hours ago?
  * More importantly, what do you *understand* now that you didn't 3 hours ago?
* If you had to sum up what you just did in a few sentences to someone, how would you do it?
* What aspects of AI fascinate you?
  * What problems do you want to solve?
  * What algorithms do you think are awesome?
* What sort of moral/ethical or legal issues can you see?
  * Self-driving cars - who is at fault in an accident?
  * Face recognition - what happens when it's wrong?

# Codelab

The first thing you will need to do is login and install some libraries on CSX. Follow the guide [[here|Getting Setup]]

* [[Classic Classification Problem|]] - recognizing handwritten characters from an image - (aka Optical Character Recognition)
* [[Reinforcement Learning|]] - learn by doing, and failing several thousand times, to play a game
* [[Convolution Networks|]] - advanced computer vision image recognition
* [[LSTM Generator|LSTM_Generator]] - let your computer write for you!
