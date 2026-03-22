from openreward.environments import Server

from lawbench import LawBench

if __name__ == "__main__":
    server = Server([LawBench])
    server.run()
