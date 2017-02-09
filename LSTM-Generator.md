# LSTM Generator

LSTM stands for "Long Short-Term Memory." It is a type of [recurrent neural network](https://en.wikipedia.org/wiki/Recurrent_neural_network). A Long Short-Term Memory Recurrent Neural Network (LSTM RNN) was recently used to write a screenplay, which was then directed, acted, produced, and submitted to a film festival. Although you don't have to, it might be worth watching.

[Article on *Sunspring*, a sci-fi short film](https://arstechnica.com/the-multiverse/2016/06/an-ai-wrote-this-movie-and-its-strangely-moving/)

## Recurrent Neural Networks

The idea behind a recurrent neural network is if you took the output of a node at one step, and used it as part of the input in the next step. Where a classic fully-connected network might look like this:

![classic network](https://poweltalwar.files.wordpress.com/2015/01/p11.png)

A recurrent network might look like this: (note the arrows coming out of the last output node)

![recurrent network](https://www.researchgate.net/profile/Yen-Ming_Chiang/publication/222562767/figure/fig2/AS:305112384851969@1449755869325/Fig-2-The-architecture-of-a-recurrent-neural-network.png)

Recurrent neural networks are a large class of neural networks.

## LSTM model

![LSTM unit](https://upload.wikimedia.org/wikipedia/commons/d/d5/Long_Short_Term_Memory.png)

The LSTM model uses a neuron unit that is able to retain its state over time, as well as reset that state depending on the input signals and trainable parameter weights. This allows it to keep track of information over a period of time.

The power of LSTM is used for many problems that are continuous over time. Problems include speech recognition and dictation, handwriting recognition by analyzing individual strokes over time rather than pixel images, and pretty much anything that varies in time. LSTM's memory cells provide a way for information in the past to affect the present. For instance, in speech recognition, it can be difficult to classify the raw audio signal into individual "[phonemes](https://en.wikipedia.org/wiki/Phoneme)" or sounds. Oftentimes, the sounds of two words may be very similar, however the surrounding context may help to determine the correct word or sound. We do this all the time in conversation, using what has just been said to help us figure out what is *being* said, as some words and sounds are more *likely* to follow others. An LSTM network can be trained to utilize those associations through the same gradient descent method that we have already discussed, although there are modifications to deal with gradients over time, such as the *full backpropagation through time algorithm*.

Given this powerful tool, we can also process text or musical notes as a signal that varies in time. For music, as time progresses, the note changes. For text, we can think of starting at the first word or character, and as 'time' progresses, more text is read sequentially, and the words change. In this way we can also use LSTM and recurrent networks to work with sequences of text, words, or anything really.

With the MNIST data set, we were interested in *classifying* a given input, using a supervised learning system where all of our inputs were already labeled with the "correct" value. The goal of the network was to produce the correct classification for any given input. In this example, our network will be fed some text, and the goal will be to *predict* what comes next. After every prediction, we can feed that back into the network, and continue asking the network to produce more predictions. In this way, we will use an AI neural network to **generate** new text that is *similar* to the text that it was trained on. If the network has only ever seen ranting forum posts, it will predict text that is similar to ranting forum posts. In our example, we will use a large collection of Shakespeare as the *corpus*, or training data.

## Code

This code is adapted from TFLearn's own documentation examples.

First, import everything. Note that we need to import a few more libraries to download and handle the data this time.

The next step is to download the Shakespeare quotes, and process it.

And finally, build the network.

We now train the network. This will take some time, on the order of several hours. To speed things up, a *pretrained* model is provided. Download and load the pretrained model.

And start generating Shakespeare quotes!

# Analysis

I think it's important now to think about what we've done here. Without providing any explicit information about English grammar, word choice, or format, a computer program has produced results that are passable English text. However, it seems to be gibberish. There are no coherent thoughts, or ideas. It simply doesn't make sense, even though at first glance, it does **appear** similar to Shakespeare's writing.

However, the feat of being able to follow English grammar rules relatively successfully is a testament to the power of modern AI methods. Natural language processing has been a particularly tricky subject for computers until recently. Attempts at hardcoding every rule and syntax of our grammar have led to relatively low success rates for a vast amount of effort. With a neural network, almost no human effort was used, and a relatively small amount of CPU time was used (a few hours on CSX).

Another interesting thing to note is what lies in the actual generated content. [Here](https://cinefilesreviews.com/2016/06/12/an-in-depth-analysis-of-sunspring-2016-the-short-film-written-by-a-computer/) is an in-depth movie review on *Sunspring*, the AI-produced screenplay. Like our Shakespeare quotes, the short film lacks real coherence and meaning, yet the analysis is strikingly thoughtful. What is the takeaway from this? Is there some subtly vague meaning or understanding within this seemingly empty computer program? Or are we just that good at projecting our own thoughts and values on anything and everything? While this may be a simple example, there is a lot to think about here.

### References

* ["LSTM: A Search Space Odyssey"](https://arxiv.org/pdf/1503.04069.pdf)
* [Long short-term memory | Wikipedia](https://en.wikipedia.org/wiki/Long_short-term_memory)
