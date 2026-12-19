#include "bro/main_window.hpp"
#include "bro/version.hpp"

#include <QApplication>
#include <QDir>
#include <QMessageBox>

#include <exception>

int main(int argc, char* argv[]) {
    QApplication application(argc, argv);
    QCoreApplication::setOrganizationName(QStringLiteral("BRO"));
    QCoreApplication::setApplicationName(QStringLiteral("BRO_AI"));
    application.setApplicationDisplayName(QStringLiteral("BRO AI"));
    application.setStyle(QStringLiteral("Fusion"));

    try {
        bro::cpuThreadCount();
        bro::MainWindow window;
        window.setWindowTitle(
            QStringLiteral("BRO AI %1").arg(QStringLiteral(BRO_AI_VERSION)));
        window.show();
        return application.exec();
    } catch (const std::exception& exception) {
        QMessageBox::critical(
            nullptr,
            QStringLiteral("BRO AI"),
            QString::fromUtf8(exception.what()));
        return 1;
    }
}
