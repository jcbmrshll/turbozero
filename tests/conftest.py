import signal

# a shell script's background jobs start with Ctrl-C ignored, and so would the processes that tests
# start and then interrupt
signal.signal(signal.SIGINT, signal.default_int_handler)
