from operations import f_recognition, f_registration
from utils import defaults_vars as dv


def main():
    print("=" * 50)
    print("SISTEMA DE RECONHECIMENTO FACIAL - CHEGUEI")
    print("=" * 50)

    if not dv.HARDWARE_SERVICE_TOKEN:
        print("Aviso: HARDWARE_SERVICE_TOKEN não definido. A API responderá 401 ao listar/cadastrar usuários.")

    while True:
        print("\nMenu Principal:")
        print("  1 - Registrar um colaborador")
        print("  2 - Reconhecer (faces cadastradas na API/banco)")
        print("  3 - Sair")

        operation = input("\nEscolha uma opção: ").strip()

        if operation == "1":
            print("\n" + "=" * 50)
            print("REGISTRO DE COLABORADOR")
            print("=" * 50)
            try:
                registration = f_registration.Registration()
                registration.run()
            except Exception as e:
                print(f"Erro durante o registro: {e}")

        elif operation == "2":
            print("\n" + "=" * 50)
            print("RECONHECIMENTO (FACES DA API/BANCO)")
            print("=" * 50)
            try:
                recognition = f_recognition.Recognition()
                recognition.run()
            except Exception as e:
                print(f"Erro durante o reconhecimento: {e}")

        elif operation == "3":
            print("\nEncerrando sistema...")
            break
        else:
            print("\nOpção inválida! Por favor, escolha 1, 2 ou 3.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSistema interrompido pelo usuário.")
    except Exception as e:
        print(f"\nErro fatal: {e}")
