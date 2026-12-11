import AppKit
import WebKit
import PDFKit

guard CommandLine.arguments.count >= 4 else {
    fputs("Usage: render_camera_pdf <input.html> <output.pdf> <preview_dir>\n", stderr)
    exit(1)
}

let htmlPath = CommandLine.arguments[1]
let outPdfPath = CommandLine.arguments[2]
let previewDir = CommandLine.arguments[3]

let app = NSApplication.shared
app.setActivationPolicy(.accessory)

// Exact A4 dimensions at 72 DPI
let pageW: CGFloat = 595.28
let pageH: CGFloat = 841.89

final class PaperRenderer: NSObject, WKNavigationDelegate {
    let webView: WKWebView
    let window: NSWindow

    init(url: URL) {
        let frame = NSRect(x: 0, y: 0, width: pageW, height: pageH)
        window = NSWindow(contentRect: frame, styleMask: [.borderless], backing: .buffered, defer: false)
        let cfg = WKWebViewConfiguration()
        webView = WKWebView(frame: frame, configuration: cfg)
        super.init()
        window.contentView = webView
        webView.navigationDelegate = self
        webView.loadFileURL(url, allowingReadAccessTo: url.deletingLastPathComponent().deletingLastPathComponent())
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
            let inspectJS = """
            (() => {
              const pages = [...document.querySelectorAll('.paper-page')];
              const metrics = pages.map((p, idx) => {
                const body = p.querySelector('.page-inner') || p;
                return {
                  page: idx + 1,
                  clientH: p.clientHeight,
                  scrollH: p.scrollHeight,
                  innerH: Math.round(body.getBoundingClientRect().height),
                  overflow: p.scrollHeight > p.clientHeight + 2
                };
              });
              return JSON.stringify({ count: pages.length, metrics });
            })()
            """
            webView.evaluateJavaScript(inspectJS) { res, err in
                guard let jsonStr = res as? String,
                      let jsonData = jsonStr.data(using: .utf8),
                      let info = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any],
                      let count = info["count"] as? Int,
                      let metrics = info["metrics"] as? [[String: Any]] else {
                    fputs("Failed to inspect pages: \(String(describing: err))\n", stderr)
                    exit(2)
                }

                var hasOverflow = false
                for m in metrics {
                    let p = m["page"] as? Int ?? 0
                    let sh = m["scrollH"] as? Int ?? 0
                    let ch = m["clientH"] as? Int ?? 0
                    let ih = m["innerH"] as? Int ?? 0
                    let ov = m["overflow"] as? Bool ?? false
                    print("Page \(p): inner=\(ih)pt / page=\(ch)pt (scrollH=\(sh)pt) overflow=\(ov)")
                    if ov { hasOverflow = true }
                }
                if hasOverflow {
                    fputs("ERROR: One or more pages overflowed A4 height!\n", stderr)
                    exit(5)
                }

                let totalH = CGFloat(count) * pageH
                self.window.setContentSize(NSSize(width: pageW, height: totalH))
                webView.frame = NSRect(x: 0, y: 0, width: pageW, height: totalH)

                DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                    let linkJS = """
                    (() => {
                      const links = [...document.querySelectorAll('a[href^="http"]')].map(a => {
                        const r = a.getBoundingClientRect();
                        return { href: a.href, x: r.left, y: r.top, w: r.width, h: r.height };
                      });
                      return JSON.stringify(links);
                    })()
                    """
                    webView.evaluateJavaScript(linkJS) { linkRes, _ in
                        var linkItems: [[String: Any]] = []
                        if let lStr = linkRes as? String,
                           let lData = lStr.data(using: .utf8),
                           let parsed = try? JSONSerialization.jsonObject(with: lData) as? [[String: Any]] {
                            linkItems = parsed
                        }

                        let pdfCfg = WKPDFConfiguration()
                        pdfCfg.rect = CGRect(x: 0, y: 0, width: pageW, height: totalH)
                        webView.createPDF(configuration: pdfCfg) { result in
                            switch result {
                            case .success(let data):
                                guard let srcDoc = PDFDocument(data: data), let singlePage = srcDoc.page(at: 0) else {
                                    fputs("Could not load generated PDF data\n", stderr)
                                    exit(3)
                                }
                                let outDoc = PDFDocument()
                                try? FileManager.default.createDirectory(atPath: previewDir, withIntermediateDirectories: true)

                                for i in 0..<count {
                                    guard let pageCopy = singlePage.copy() as? PDFPage else { exit(3) }
                                    let yBottom = totalH - CGFloat(i + 1) * pageH
                                    let box = CGRect(x: 0, y: yBottom, width: pageW, height: pageH)
                                    pageCopy.setBounds(box, for: .mediaBox)
                                    pageCopy.setBounds(box, for: .cropBox)

                                    // Ensure external hyperlinks are clickable PDF annotations in cropBox coordinates
                                    for item in linkItems {
                                        guard let href = item["href"] as? String,
                                              let lx = item["x"] as? Double,
                                              let ly = item["y"] as? Double,
                                              let lw = item["w"] as? Double,
                                              let lh = item["h"] as? Double,
                                              let url = URL(string: href) else { continue }
                                        let pageIdx = Int(CGFloat(ly) / pageH)
                                        if pageIdx == i {
                                            // Convert top-down HTML coordinate to bottom-up PDF coordinate in singlePage space
                                            let pdfY = totalH - CGFloat(ly) - CGFloat(lh)
                                            let annotBounds = CGRect(x: CGFloat(lx), y: pdfY, width: CGFloat(lw), height: CGFloat(lh))
                                            let annot = PDFAnnotation(bounds: annotBounds, forType: .link, withProperties: nil)
                                            annot.action = PDFActionURL(url: url)
                                            annot.border = PDFBorder()
                                            annot.border?.lineWidth = 0
                                            pageCopy.addAnnotation(annot)
                                        }
                                    }
                                    outDoc.insert(pageCopy, at: i)
                                }

                                // Save with PDF metadata
                                outDoc.documentAttributes?[PDFDocumentAttribute.titleAttribute] = "Five-Day Price Prediction and Portfolio Selection in CSI 300 A-Shares"
                                outDoc.documentAttributes?[PDFDocumentAttribute.authorAttribute] = "Yifei Lu (陆逸霏)"
                                outDoc.documentAttributes?[PDFDocumentAttribute.subjectAttribute] = "Machine Learning Investment Coursework, Task 2"
                                outDoc.write(to: URL(fileURLWithPath: outPdfPath))

                                // Rasterize clean 180-DPI page previews for visual verification
                                if let checkDoc = PDFDocument(url: URL(fileURLWithPath: outPdfPath)) {
                                    for i in 0..<checkDoc.pageCount {
                                        guard let pg = checkDoc.page(at: i) else { continue }
                                        let scale: CGFloat = 180.0 / 72.0
                                        let imgSize = NSSize(width: pageW * scale, height: pageH * scale)
                                        let img = pg.thumbnail(of: imgSize, for: .cropBox)
                                        if let tiff = img.tiffRepresentation,
                                           let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]) {
                                            try? png.write(to: URL(fileURLWithPath: "\(previewDir)/page-\(i+1).png"))
                                        }
                                    }
                                    print("Successfully wrote \(checkDoc.pageCount)-page vector PDF and PNG previews.")
                                }
                                exit(0)
                            case .failure(let e):
                                fputs("createPDF failed: \(e)\n", stderr)
                                exit(4)
                            }
                        }
                    }
                }
            }
        }
    }
}

let renderer = PaperRenderer(url: URL(fileURLWithPath: htmlPath))
DispatchQueue.main.asyncAfter(deadline: .now() + 20) {
    fputs("Timeout waiting for WebKit PDF render\n", stderr)
    exit(9)
}
app.run()
