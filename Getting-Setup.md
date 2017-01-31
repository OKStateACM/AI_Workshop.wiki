
#Getting setup

You will be doing most of your work on CSX for this workshop. We will be using tensorflow and tflearn throughout the code labs. while tensorflow in already installed, tflearn is not. Therefore, after you login you will need to install tflearn for your user account. Note that we will be using python3, and **not** python2 due to tensorflow only being installed for python3. The default python version on csx is python2. All this means is that instead of using the `python` command, you will be using `python3` command.

### logging on to csx

* Max OSX
  1. open a terminal window by going to the finder->places->utilities and opening `terminal` app *(note, not the console app)*
  2. enter `ssh Username@csx.cs.okstate.edu` replacing Username with your csx username, and accept the following prompts.
* Linux
  1. open a terminal window. If you're using linux, we assume you know how to do this.
  2. enter `ssh Username@csx.cs.okstate.edu` replacing Username with your csx username, and accept the following prompts.
* Windows
  1. download the MSI installer for [PuTTY](http://www.chiark.greenend.org.uk/~sgtatham/putty/latest.html) and run it. This should install the PuTTY ssh client. 
  2. with PuTTY open, enter your logon details to log in using ssh, with the hostname being csx.cs.okstate.edu, and connect.

###installing tflearn

run this command on csx:

`pip3.5 install --user tflearn`

to test that everything is working, load up python and try to import tflearn through the following:

`python3 -c 'import tflearn'`

you should get a warning about hdf5 not supported, but that's fine. You should now be ready to start with working on the examples!
