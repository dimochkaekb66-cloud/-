#include "bro/web_training.hpp"

#include <QCoreApplication>

#include <iostream>

int main(int argc, char* argv[]) {
    QCoreApplication app(argc, argv);

    QString error;
    const auto sources = bro::loadWebSourceRules(
        QStringLiteral(":/config/web_sources.json"), &error);
    if (sources.size() != 8) {
        std::cerr << "Expected 8 embedded sources: "
                  << error.toStdString() << '\n';
        return 1;
    }

    const auto find = [&sources](const QString& host) -> const bro::WebSourceRule* {
        for (const auto& source : sources) {
            if (source.host == host) {
                return &source;
            }
        }
        return nullptr;
    };

    const auto* python = find(QStringLiteral("docs.python.org"));
    if (!python) {
        std::cerr << "Python documentation source missing\n";
        return 2;
    }

    const auto check = [](const QString& raw, const bro::WebSourceRule& source,
                          bool expected, const char* label) {
        const bool actual = bro::isAllowedWebUrl(
            QUrl(raw, QUrl::StrictMode), source);
        if (actual != expected) {
            std::cerr << "URL policy test failed: " << label
                      << " -> " << raw.toStdString() << '\n';
            return false;
        }
        return true;
    };

    if (!check(QStringLiteral("https://docs.python.org/3/tutorial/"), *python,
               true, "valid exact HTTPS path") ||
        !check(QStringLiteral("http://docs.python.org/3/tutorial/"), *python,
               false, "HTTP must be rejected") ||
        !check(QStringLiteral("https://docs.python.org.evil.test/3/tutorial/"), *python,
               false, "lookalike host must be rejected") ||
        !check(QStringLiteral("https://sub.docs.python.org/3/tutorial/"), *python,
               false, "subdomain must be rejected") ||
        !check(QStringLiteral("https://docs.python.org/blog/"), *python,
               false, "path outside allowlisted prefix must be rejected") ||
        !check(QStringLiteral("https://docs.python.org:8443/3/tutorial/"), *python,
               false, "nonstandard port must be rejected") ||
        !check(QStringLiteral("https://docs.python.org/3/tutorial/?token=abc"), *python,
               false, "query parameters must be rejected") ||
        !check(QStringLiteral("https://docs.python.org/3/%2e%2e/blog"), *python,
               false, "encoded path traversal must be rejected") ||
        !check(QStringLiteral("https://user:pass@docs.python.org/3/tutorial/"), *python,
               false, "embedded credentials must be rejected")) {
        return 3;
    }

    std::cout << "Built-in web source registry and URL policy tests passed\n";
    return 0;
}
