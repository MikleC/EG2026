# Телеметрия экструзионной линии
Добрый день! 
КЭП-03-25
Проект обрабатывает температуру зоны 6, давление расплава и скорость протяжки. FastAPI принимает 30 отсчётов, вычисляет признаки окна и сохраняет результат в SQLite. При повторной передаче того же окна сервер возвращает запись из журнала.

## Запуск

Команды выполняются в PowerShell из корня проекта. На стенде проверены Python 3.12 и 3.13. После распаковки архива создайте локальный репозиторий командой `git init -b main`.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:DVC_SITE_CACHE_DIR = Join-Path (Get-Location) '.dvc-site'
python -m dvc repro
python verify_service.py
python -m uvicorn service:app --host 127.0.0.1 --port 8080
~~~

Панель открывается по адресу http://127.0.0.1:8080/. Сценарий в другом терминале отправляет окно с удержанием давления, затем по 160 окон штатного и изменённого режимов.

~~~powershell
python demo.py --run defence
~~~

Для отдельного тестового окна используйте `python demo.py --prefix test-0007`. Свой CSV можно передать через `--csv путь` и при необходимости добавить `--prefix` для отбора окон. Другое значение `--run` начинает новую демонстрационную серию. Данные и модель появляются после `dvc repro`. Эксперименты хранятся в локальном реестре MLflow, результаты и отчёты Evidently — в `results`.

## Контейнерный прогон

Остановите локальный Uvicorn, если у него тот же порт. Соберите сервис и создайте тему Kafka.

~~~powershell
docker compose up -d --build
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:9092 --create --if-not-exists --topic extrusion-telemetry --partitions 1 --replication-factor 1
~~~

Откройте n8n на http://127.0.0.1:5678/ и импортируйте `deploy/n8n/telemetry.json`. Для Kafka Trigger выберите учётную запись с брокером `kafka:9092`. Внутри этого стенда SSL и аутентификация отключены. Опубликуйте сценарий и подайте окна.

~~~powershell
python demo.py --jsonl --run kafka-demo | docker compose exec -T kafka /opt/kafka/bin/kafka-console-producer.sh --bootstrap-server kafka:9092 --topic extrusion-telemetry
~~~

Grafana доступна на http://127.0.0.1:3000/. В завершённом прогоне на панели было 321 обработанное окно. У контрольной серии Evidently показал p = 0,209625. Для серии со сдвигом на +4 °C сервис зарегистрировал дрейф.

## Чтение с SimInTech

Для клиента OPC UA установите `python -m pip install asyncua==1.1.8`. Он читает три поля из пространства имён `ua` и пишет принятые сервисом отсчёты в CSV.

~~~powershell
python opcua_read.py --endpoint opc.tcp://127.0.0.1:48443 --series v44 --windows 3
~~~

На стенде (имитация версии 44) записаны три окна по 30 отсчётов. Во всех трёх окнах показания были постоянными и модель выдала предупреждение. Прогон подтвердил чтение, доставку и сохранение результата. Метрики классификации получены отдельно на синтетической тестовой выборке
