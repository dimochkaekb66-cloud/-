import html
import sys
import math
from pathlib import Path

from PySide6.QtCore import QThread, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTextEdit, QLineEdit, QFileDialog, QTabWidget, QListWidget,
    QMessageBox, QProgressBar, QSpinBox, QSplitter, QFrame
)

from bro_ai.storage import (
    load_chats, save_chats, MODEL_FILE as LEGACY_MODEL_FILE,
    NATIVE_MODEL_FILE as MODEL_FILE, CORPUS_FILE,
)
from bro_ai.training import train_model, load_model, reply, ENGINE_INFO
from bro_ai.update import check_latest_release
from bro_ai.version import APP_VERSION
from bro_ai.theme import APP_STYLE


class TrainerThread(QThread):
    progress = Signal(int, int, float, float)
    done = Signal(int, float)
    failed = Signal(str)

    def __init__(self, text, steps):
        super().__init__()
        self.text = text
        self.steps = steps
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            result = train_model(
                self.text, MODEL_FILE,
                lambda step, total, loss, val_loss: self.progress.emit(step, total, loss, val_loss),
                lambda: self._stop,
                steps=self.steps
            )
            self.done.emit(*result)
        except Exception as exc:
            self.failed.emit(str(exc))


class UpdateCheckThread(QThread):
    checked = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            self.checked.emit(check_latest_release())
        except Exception as exc:
            self.failed.emit(str(exc))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BRO AI")
        self.setMinimumSize(900, 650)
        self.resize(1120, 760)
        self.chats = load_chats()
        self.current_chat = None
        self.model = self.stoi = self.itos = None
        self.thread = None
        self.update_thread = None

        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(self.make_chat_tab(), "  Чат  ")
        tabs.addTab(self.make_training_tab(), "  Обучение  ")
        self.setCentralWidget(tabs)
        self.refresh_chat_list()
        self.try_load_model()

    def make_chat_tab(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        splitter = QSplitter()

        left = QWidget()
        left.setObjectName("sidebar")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(15, 18, 15, 15)
        brand = QLabel("BRO AI")
        brand.setObjectName("brand")
        brand_sub = QLabel("YOUR LOCAL AI")
        brand_sub.setObjectName("brandSub")
        section = QLabel("ТВОИ ДИАЛОГИ")
        section.setObjectName("sectionHint")
        left_layout.addWidget(brand)
        left_layout.addWidget(brand_sub)
        left_layout.addSpacing(15)
        left_layout.addWidget(section)
        self.chat_list = QListWidget()
        self.chat_list.currentRowChanged.connect(self.select_chat)
        new_btn = QPushButton("＋  Новый чат")
        new_btn.setObjectName("primaryButton")
        new_btn.clicked.connect(self.new_chat)
        left_layout.addWidget(new_btn)
        left_layout.addWidget(self.chat_list)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.status = QLabel("○  Модель не обучена")
        self.status.setObjectName("statusPill")
        self.status.setProperty("offline", "true")
        self.update_btn = QPushButton("↻  Проверить обновления")
        self.update_btn.setObjectName("subtleButton")
        self.update_btn.clicked.connect(self.check_for_updates)
        header = QHBoxLayout()
        header.addWidget(self.status, 1)
        header.addWidget(self.update_btn)
        self.chat_view = QTextEdit()
        self.chat_view.setObjectName("chatView")
        self.chat_view.setReadOnly(True)
        self.chat_view.setUndoRedoEnabled(False)
        self.chat_view.setFrameShape(QFrame.Shape.NoFrame)
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText("Напиши сообщение BRO AI…")
        self.prompt.returnPressed.connect(self.send_message)
        send_btn = QPushButton("Отправить  ➤")
        send_btn.setObjectName("primaryButton")
        send_btn.clicked.connect(self.send_message)
        row = QHBoxLayout()
        row.addWidget(self.prompt)
        row.addWidget(send_btn)
        right_layout.addLayout(header)
        right_layout.addWidget(self.chat_view)
        right_layout.addLayout(row)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([230, 720])
        layout.addWidget(splitter)
        return page

    def make_training_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(25, 22, 25, 24)
        layout.setSpacing(14)
        title = QLabel("Обучение BRO AI")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Добавляй тексты и следи за прогрессом обучения.")
        subtitle.setObjectName("sectionHint")
        engine_info = QLabel(f"Вычислительное ядро: {ENGINE_INFO}")
        engine_info.setObjectName("muted")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(engine_info)
        intro = QLabel(
            "BRO AI создаёт собственные случайные веса и учится предсказывать следующий символ "
            "в твоих TXT-файлах. Вычисления выполняет нативный C++-движок на LibTorch. "
            "Это обучение с нуля, а не подключение готовой модели."
        )
        intro.setWordWrap(True)
        intro.setObjectName("sectionHint")
        self.files_label = QLabel("TXT-файлы ещё не добавлены.")
        self.files_label.setObjectName("muted")
        self.steps = QSpinBox()
        self.steps.setRange(50, 20000)
        self.steps.setValue(1200)
        self.progress = QProgressBar()
        self.loss_label = QLabel("Ожидание запуска обучения")
        self.loss_label.setObjectName("muted")
        self.validation_label = QLabel("Проверочная ошибка: ожидание обучения")
        self.validation_label.setObjectName("muted")
        self.error_title = QLabel("Сглаженная ошибка обучения (loss) — чем ниже, тем лучше")
        self.error_title.setObjectName("sectionHint")
        self.error_bar = QProgressBar()
        self.error_bar.setObjectName("lossBar")
        self.error_bar.setRange(0, 1000)
        self.error_bar.setValue(1000)
        self.error_bar.setFormat("Ошибка: ожидание обучения")
        self.error_bar.setToolTip(
            "Показывает сглаженную ошибку предсказания следующего символа. "
            "Проверочная ошибка считается на отдельной части TXT-файла. "
            "Это не процент неправильных ответов."
        )
        self.train_btn = QPushButton("＋  Добавить TXT-файлы")
        self.train_btn.setObjectName("subtleButton")
        self.train_btn.clicked.connect(self.choose_files)
        self.start_btn = QPushButton("▶  Начать обучение")
        self.start_btn.setObjectName("primaryButton")
        self.start_btn.clicked.connect(self.start_training)
        self.stop_btn = QPushButton("Остановить")
        self.stop_btn.setObjectName("subtleButton")
        self.stop_btn.clicked.connect(self.stop_training)
        self.stop_btn.setEnabled(False)
        layout.addWidget(intro)
        layout.addWidget(self.files_label)
        row = QHBoxLayout()
        row.addWidget(QLabel("Шагов обучения:"))
        row.addWidget(self.steps)
        layout.addLayout(row)
        layout.addWidget(self.train_btn)
        layout.addWidget(self.start_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.progress)
        layout.addWidget(self.loss_label)
        layout.addWidget(self.validation_label)
        layout.addWidget(self.error_title)
        layout.addWidget(self.error_bar)
        layout.addStretch()
        return page


    def check_for_updates(self):
        if self.update_thread and self.update_thread.isRunning():
            return
        self.update_btn.setEnabled(False)
        self.update_btn.setText("Проверяю…")
        self.update_thread = UpdateCheckThread()
        self.update_thread.checked.connect(self.on_update_check_done)
        self.update_thread.failed.connect(self.on_update_check_failed)
        self.update_thread.finished.connect(self.on_update_check_finished)
        self.update_thread.start()

    def on_update_check_done(self, result):
        if result.get("not_published"):
            QMessageBox.information(
                self, "Обновления BRO AI",
                f"Сейчас установлена версия {APP_VERSION}. "
                "На GitHub пока нет опубликованного релиза. "
                "Проверка соединения работает, но новых версий ещё не опубликовано."
            )
            return
        if result.get("available"):
            answer = QMessageBox.question(
                self, "Доступно обновление BRO AI",
                f"Доступна версия {result['latest']} (установлена {APP_VERSION}).\n"
                "Открыть страницу официального обновления на GitHub?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if answer == QMessageBox.StandardButton.Yes:
                QDesktopServices.openUrl(QUrl(result["url"]))
        else:
            QMessageBox.information(
                self, "Обновления BRO AI",
                f"У тебя актуальная версия BRO AI: {APP_VERSION}."
            )

    def on_update_check_failed(self, message):
        QMessageBox.warning(
            self, "Не удалось проверить обновления",
            "BRO AI не смогла связаться с GitHub. Возможно, нет интернета "
            "или соединение временно недоступно. Приложение продолжит работать офлайн.\n\n"
            f"Подробности: {message}"
        )

    def on_update_check_finished(self):
        self.update_btn.setEnabled(True)
        self.update_btn.setText("Проверить обновления")

    def try_load_model(self):
        if MODEL_FILE.exists():
            try:
                self.model, self.stoi, self.itos = load_model(MODEL_FILE)
                self.status.setText("●  C++-модель загружена")
                self.status.setProperty("offline", "false")
                self.status.style().unpolish(self.status)
                self.status.style().polish(self.status)
            except Exception as exc:
                self.status.setText(f"Ошибка загрузки C++-модели: {exc}")
                self.status.setProperty("offline", "true")
                self.status.style().unpolish(self.status)
                self.status.style().polish(self.status)
        elif LEGACY_MODEL_FILE.exists():
            self.status.setText("○  Старая Python-модель сохранена — нужна тренировка C++")
            self.status.setProperty("offline", "true")
            self.status.style().unpolish(self.status)
            self.status.style().polish(self.status)

    def refresh_chat_list(self):
        self.chat_list.clear()
        for chat in self.chats:
            self.chat_list.addItem(chat.get("title", "Новый чат"))

    def new_chat(self):
        chat = {"title": "Новый чат", "messages": []}
        self.chats.append(chat)
        save_chats(self.chats)
        self.refresh_chat_list()
        self.chat_list.setCurrentRow(len(self.chats) - 1)
        self.current_chat = chat
        self.render_chat()

    def select_chat(self, index):
        if 0 <= index < len(self.chats):
            self.current_chat = self.chats[index]
            self.render_chat()

    def render_chat(self):
        self.chat_view.clear()
        if not self.current_chat or not self.current_chat.get("messages"):
            self.chat_view.setHtml(
                '<h2 style="color:#f1f5fb;">Добро пожаловать в BRO AI</h2>'
                '<p style="color:#8d9bb2;">Твой локальный ИИ-проект. Напиши сообщение, '
                'чтобы начать диалог. Если модель ещё не обучена, открой вкладку '
                '«Обучение» и загрузи TXT-файлы.</p>'
            )
            return

        for item in self.current_chat.get("messages", []):
            role = str(item.get("role", ""))
            message = html.escape(str(item.get("text", ""))).replace("\n", "<br>")
            if role == "Ты":
                self.chat_view.append(
                    '<p align="right"><span style="color:#9db7dc;">ТЫ</span><br>'
                    '<span style="background-color:#24446f; color:#ffffff;">&nbsp; '
                    f'{message} &nbsp;</span></p>'
                )
            else:
                self.chat_view.append(
                    '<p align="left"><span style="color:#77cdb5;">BRO AI</span><br>'
                    '<span style="background-color:#19263a; color:#e6edf7;">&nbsp; '
                    f'{message} &nbsp;</span></p>'
                )
        cursor = self.chat_view.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.chat_view.setTextCursor(cursor)
        self.chat_view.ensureCursorVisible()

    def send_message(self):
        text = self.prompt.text().strip()
        if not text:
            return
        if self.model is None:
            QMessageBox.information(self, "BRO AI", "Сначала обучи BRO AI на TXT-файлах.")
            return
        if self.current_chat is None:
            self.new_chat()
        self.current_chat["messages"].append({"role": "Ты", "text": text})
        if self.current_chat.get("title") == "Новый чат":
            self.current_chat["title"] = text[:28]
        try:
            answer = reply(self.model, self.stoi, self.itos, text)
        except Exception as exc:
            answer = f"Ошибка генерации: {exc}"
        self.current_chat["messages"].append({"role": "BRO AI", "text": answer})
        save_chats(self.chats)
        self.refresh_chat_list()
        self.chat_list.setCurrentRow(self.chats.index(self.current_chat))
        self.render_chat()
        self.prompt.clear()

    def choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Выбери TXT-файлы", "", "Текстовые файлы (*.txt)")
        if not paths:
            return
        chunks = []
        for path in paths:
            try:
                chunks.append(Path(path).read_text(encoding="utf-8-sig"))
            except UnicodeDecodeError:
                chunks.append(Path(path).read_text(encoding="cp1251", errors="replace"))
        self.training_text = "\n\n".join(chunks)
        CORPUS_FILE.parent.mkdir(exist_ok=True)
        CORPUS_FILE.write_text(self.training_text, encoding="utf-8")
        self.files_label.setText(f"Добавлено файлов: {len(paths)}. Символов в корпусе: {len(self.training_text):,}")
        self.start_btn.setEnabled(True)

    def start_training(self):
        text = getattr(self, "training_text", "")
        if not text and CORPUS_FILE.exists():
            text = CORPUS_FILE.read_text(encoding="utf-8")
        if not text:
            QMessageBox.information(self, "BRO AI", "Сначала добавь TXT-файлы.")
            return
        if ENGINE_INFO == "C++ engine unavailable":
            QMessageBox.critical(
                self, "C++-движок не загружен",
                "Нативный движок BRO AI не найден. Переустанови приложение "
                "из официальной Windows-сборки."
            )
            return
        self.start_btn.setEnabled(False)
        self.train_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress.setValue(0)
        self.loss_label.setText("Обучение запускается…")
        self.validation_label.setText("Проверочная ошибка: рассчитывается…")
        self.error_bar.setValue(1000)
        self.error_bar.setFormat("Loss: рассчитывается…")
        self.thread = TrainerThread(text, self.steps.value())
        self.thread.progress.connect(self.on_progress)
        self.thread.done.connect(self.on_done)
        self.thread.failed.connect(self.on_failed)
        self.thread.start()

    def on_progress(self, step, total, loss, val_loss):
        self.progress.setMaximum(total)
        self.progress.setValue(step)
        self.loss_label.setText(
            f"Шаг: {step}/{total} | Сглаженный loss: {loss:.4f}"
        )
        if math.isfinite(val_loss):
            self.validation_label.setText(
                f"Проверочный loss: {val_loss:.4f} (отложенная часть текста)"
            )
        else:
            self.validation_label.setText(
                "Проверочный loss: нужно больше текста для отдельной проверки"
            )
        self.error_bar.setValue(max(0, min(1000, int(loss * 100))))
        self.error_bar.setFormat(f"Сглаженный loss: {loss:.4f} — меньше = лучше")

    def stop_training(self):
        if self.thread:
            self.thread.stop()
            self.stop_btn.setEnabled(False)

    def on_done(self, steps, loss):
        self.finish_training()
        self.try_load_model()
        QMessageBox.information(self, "BRO AI", f"Обучение завершено.\nШагов: {steps}\nПоследний сглаженный loss: {loss:.4f}")

    def on_failed(self, message):
        self.finish_training()
        QMessageBox.critical(self, "Ошибка обучения", message)

    def finish_training(self):
        self.start_btn.setEnabled(True)
        self.train_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def closeEvent(self, event):
        if self.thread and self.thread.isRunning():
            self.thread.stop()
            self.thread.wait(3000)
        save_chats(self.chats)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
