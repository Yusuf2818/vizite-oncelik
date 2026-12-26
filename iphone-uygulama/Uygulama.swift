// Vizite Öncelik: iPhone uygulaması
// Ekranlar ve K-means hesabı uygulamanın içindeki index.html dosyasında. İnternet gerekmez.
import SwiftUI
import WebKit

@main
struct ViziteUygulamasi: App {
    var body: some Scene {
        WindowGroup {
            ZStack {
                Color(UIColor.systemBackground).ignoresSafeArea()
                Ekran().ignoresSafeArea(.keyboard)
            }
        }
    }
}

struct Ekran: UIViewRepresentable {
    func makeUIView(context: Context) -> WKWebView {
        let sayfa = WKWebView()
        sayfa.isOpaque = false
        // Sabit adres: hasta listesi uygulama kapansa da telefonda saklanır
        let adres = URL(string: "https://vizite.localhost/")
        if let dosya = Bundle.main.url(forResource: "index", withExtension: "html"),
           let icerik = try? String(contentsOf: dosya, encoding: .utf8) {
            sayfa.loadHTMLString(icerik, baseURL: adres)
        }
        return sayfa
    }

    func updateUIView(_ sayfa: WKWebView, context: Context) {}
}
