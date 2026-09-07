import socket
import time

SERVER_IP = "192.168.1.129"
PORT = 5008

client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

try:
    print(f"Connecting to server at {SERVER_IP}...")
    client_socket.connect((SERVER_IP, PORT))

    message = "open"
    i = 0
    while i < 5:
        if message == "open":
            message = "close"
        elif message == "close":
            message = "open"
        client_socket.sendall(message.encode('utf-8'))
        i = i+1
        time.sleep(2)
    print("Message sent successfully.")


finally:
    client_socket.close()

