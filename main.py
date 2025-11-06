from operations import f_registration,f_recognition

while True:
    operation = (input("Qual operação deseja realizar? \n"
                      "1 - Registrar um colaborador \n"
                      "2 - Reconhecer um colaborador \n"
                      "3 - Sair \n"))

    if operation is '1':
        print("Registrando colaborador")
        f_registration.Registration().run()
    elif operation is '2':
        print("Reconhecendo um colaborador")
        f_recognition.Recognition().run()
    else:
        break